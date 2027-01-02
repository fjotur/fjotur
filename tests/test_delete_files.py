"""The files of a model that is not run, deleted where they are asked to be and nothing else with them."""

import dataclasses
import json
import os
import stat
import sys
from types import SimpleNamespace

import pytest

from fjotur.engines.whole.image_format import MAGIC
from fjotur.host import delete_files
from fjotur.host.delete_files import Kept, Removals, asks_said, delete, frees, names_of, standing
from fjotur.models import catalog

posix = pytest.mark.skipif(sys.platform == "win32", reason="links are made otherwise there")
MODEL = "Qwen/Qwen4-35B-A3B"
OTHER = "Qwen/Qwen2.5-0.5B-Instruct"


MARK = len(json.dumps({"size": 1000, "sha256": "x"}))
ALL = 1000 + 50 + 1000 + 7 + 2 * MARK - 2  # the numbers, the guessing layer's, the model laid out, half a download, and two marks


def pins():
    """The catalog, one model of it with a layer for guessing as well."""
    models = dict(catalog.shipped())
    return {**models, MODEL: dataclasses.replace(models[MODEL], guessing=models[OTHER].whole)}


def put(folder, name, size=100, mark=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"n" * size)
    if mark:
        (folder / (name + ".verified")).write_text(json.dumps({"size": size, "sha256": "x"}))


@pytest.fixture
def models(tmp_path):
    """Fjotur's folder of models: one with all it can have, another beside it, and things that are nobody's to delete."""
    root = tmp_path / "models"
    whole, stem = root / "whole", MODEL.replace("/", "--")
    put(whole, stem + ".npz", 1000), put(whole, stem + ".guessing.npz", 50)
    (whole / (stem + ".img")).write_bytes(MAGIC + b"l" * 992)
    (whole / (stem + ".npz.partial")).write_bytes(b"h" * 7)
    put(whole, OTHER.replace("/", "--") + ".npz", 300)
    (whole / (stem + "-of-my-own.npz")).write_bytes(b"mine")
    (whole / (stem + ".npz.notes")).write_text("mine")
    (root / "original" / "Qwen--x" / "rev").mkdir(parents=True)
    (root / "original" / "Qwen--x" / "rev" / "tokenizer.json").write_text("{}")
    return root


def left(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir())


def test_the_models_own_files_go_and_no_other(models):
    pinned = pins()
    before = left(models)
    assert frees(models, pinned[MODEL]) == ALL == 1000 + 50 + 1000 + 7 + 2 * MARK - 2 and left(models) == before
    assert delete(models, pinned[MODEL]) == ALL
    stem = MODEL.replace("/", "--")
    assert left(models) == sorted(["original/Qwen--x/rev/tokenizer.json", f"whole/{stem}-of-my-own.npz", f"whole/{stem}.npz.notes",
                                   *(f"whole/{OTHER.replace('/', '--')}.npz{end}" for end in ("", ".verified"))])
    assert delete(models, pinned[MODEL]) == 0 == frees(models, pinned[MODEL])  # nothing there: nothing is wrong
    assert delete(models.parent / "no such folder", pinned[MODEL]) == 0


def test_every_name_lies_in_the_folder_for_every_model_there_is():
    for name, model in pins().items():
        for one in names_of(model):
            assert one.name.startswith(name.replace("/", "--") + ".") and not set(one.name) & set("/\\:\0")
    for bad in ("..", "a:b", "a\\b", "a\0b"):
        with pytest.raises(ValueError, match="would not lie in the folder of models"):
            names_of(SimpleNamespace(name=bad + "\\c", whole=object(), guessing=None))


def kept(models, code):
    before = left(models)
    with pytest.raises(Kept) as why:
        delete(models, pins()[MODEL])
    assert why.value.code == code and left(models) == before and frees(models, pins()[MODEL]) == 0
    return str(why.value)


@pytest.mark.parametrize("name", [".npz", ".img", ".npz.partial", ".guessing.npz", ".npz.verified"])
@posix
def test_a_link_among_them_is_not_deleted_nor_gone_through_and_nothing_else_goes(models, tmp_path, name):
    precious = tmp_path / "precious"
    precious.write_bytes(b"n" * 1000)
    path = models / "whole" / (MODEL.replace("/", "--") + name)
    path.unlink()
    path.symlink_to(precious)
    kept(models, "link")
    assert precious.read_bytes() == b"n" * 1000 and path.is_symlink()


@posix
def test_a_folder_that_is_a_link_is_not_gone_through_and_one_above_fjoturs_own_is_its_owners_affair(models, tmp_path):
    elsewhere = tmp_path / "another disk"
    models.rename(elsewhere)
    models.symlink_to(elsewhere)  # (the whole folder of models moved to another disk)
    assert frees(models, pins()[MODEL]) == ALL
    (elsewhere / "whole").rename(tmp_path / "whole of somebody")
    (elsewhere / "whole").symlink_to(tmp_path / "whole of somebody")
    before = left(tmp_path / "whole of somebody")
    with pytest.raises(Kept) as why:
        delete(models, pins()[MODEL])
    assert why.value.code == "link" and left(tmp_path / "whole of somebody") == before


@pytest.mark.skipif(sys.platform != "win32", reason="a junction is Windows' own")
def test_a_folder_that_is_a_junction_is_not_gone_through_and_one_above_fjoturs_own_is_its_owners_affair(models, tmp_path):
    import _winapi

    victim, stem = tmp_path / "of somebody", MODEL.replace("/", "--")
    for path in (models / "whole").iterdir():  # all as Fjotur would have downloaded it, so that only the junction keeps it
        victim.mkdir(exist_ok=True)
        (victim / path.name).write_bytes(path.read_bytes())
    (models / "whole").rename(tmp_path / "moved")
    _winapi.CreateJunction(str(victim), str(models / "whole"))
    before = left(victim)
    with pytest.raises(Kept) as why:
        delete(models, pins()[MODEL])
    assert why.value.code == "link" and left(victim) == before and stem + ".npz" in before and frees(models, pins()[MODEL]) == 0
    os.rmdir(models / "whole")  # the junction alone
    (tmp_path / "moved").rename(models / "whole")
    models.rename(tmp_path / "another disk")
    _winapi.CreateJunction(str(tmp_path / "another disk"), str(models))  # (the whole folder of models moved to another disk)
    assert delete(models, pins()[MODEL]) == ALL and stem + ".npz" not in left(tmp_path / "another disk" / "whole")


@posix
def test_the_folder_exchanged_for_a_link_once_it_was_looked_at_is_still_the_folder_that_was_looked_at(models, tmp_path, monkeypatch):
    victim = tmp_path / "victim"
    for path in (models / "whole").iterdir():
        put(victim, path.name, path.stat().st_size, mark=False)
    before, looked = left(victim), delete_files._there

    def exchanged(folder, model):
        found = looked(folder, model)
        (models / "whole").rename(tmp_path / "moved")
        (models / "whole").symlink_to(victim)
        return found

    monkeypatch.setattr(delete_files, "_there", exchanged)
    assert delete(models, pins()[MODEL]) == ALL
    assert left(victim) == before and MODEL.replace("/", "--") + ".npz" not in left(tmp_path / "moved")


def test_a_file_that_is_not_as_fjotur_downloaded_it_stays_with_all_the_others(models, monkeypatch):
    whole, stem = models / "whole", MODEL.replace("/", "--")
    numbers, mark = whole / (stem + ".npz"), whole / (stem + ".npz.verified")
    said = mark.read_text()
    for wrong in ('{"size": 999, "sha256": "x"}', "{}", "[]", "not json"):
        mark.write_text(wrong)
        kept(models, "not_ours")
    mark.unlink()
    assert "no mark" in kept(models, "not_ours")
    mark.write_text(said)
    image = whole / (stem + ".img")
    image.write_bytes(b"a picture of mine")
    assert "not written by Fjotur" in kept(models, "not_ours")
    image.unlink()
    image.mkdir()
    kept(models, "not_ours")
    image.rmdir()
    if hasattr(os, "getuid"):
        me = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: me + 1)
        assert "another account's" in kept(models, "not_ours")
        monkeypatch.undo()
    os.link(numbers, models.parent / "another name of it.npz")
    assert frees(models, pins()[MODEL]) == ALL - 2000  # (the model laid out is gone, and its bytes stay while another name has them)


def test_where_there_is_no_folder_to_hold_open_a_link_or_a_junction_is_seen_by_what_it_says_of_itself(models, monkeypatch):
    """Windows: a junction is no link to Python, and says so by an attribute of its own."""
    monkeypatch.setattr(os, "supports_dir_fd", set())
    model = pins()[MODEL]
    assert frees(models, model) == ALL
    real = os.lstat

    def lstat(path, **by):
        seen = real(path, **by)
        if str(path) != str(models / "whole"):
            return seen
        return SimpleNamespace(st_mode=seen.st_mode, st_file_attributes=0x410)

    monkeypatch.setattr(os, "lstat", lstat)
    kept(models, "link")
    monkeypatch.setattr(os, "lstat", real)
    monkeypatch.setattr(sys, "platform", "win32")

    def unlink(path, **by):
        raise PermissionError(13, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(os, "unlink", unlink)
    kept_ = pytest.raises(Kept, delete, models, model).value
    assert kept_.code == "in_use" and kept_.freed == 0
    monkeypatch.undo()
    monkeypatch.setattr(os, "supports_dir_fd", set())
    assert delete(models, model) == ALL


def removals(tmp_path, models, now=None, name="removals.json"):
    now = now or [1000.0]
    said = []
    return Removals(tmp_path / name, pins(), models, lambda: now[0], said.append), now, said


GO = dict(in_use=lambda name: None, drop=lambda name: True)


def test_an_ask_is_done_once_and_what_became_of_it_is_told_here_and_to_its_owner(tmp_path, models):
    kept_, now, said = removals(tmp_path, models)
    ask = {"id": "a" * 32, "model": MODEL, "left_s": 50.0}
    assert kept_.files()[MODEL] == {"disk_bytes": ALL} and set(kept_.files()) == {MODEL, OTHER}
    how = kept_.do(ask, "mini", own=False, **GO)
    assert how == {"state": "done", "id": "a" * 32, "at": 1000.0, "by": "mini", "freed_bytes": ALL} and "deleted" in said[-1] and "mini" in said[-1]
    assert kept_.files()[MODEL] == {"disk_bytes": 0, "removal": how} and kept_.gone() == [{"model": MODEL, "freed_bytes": ALL, "at": 1000.0, "by": "mini"}]
    put(models / "whole", MODEL.replace("/", "--") + ".npz", 1000)  # downloaded again, and the ask said again: also by a host started again
    again, _, _ = removals(tmp_path, models, now)
    assert kept_.do(ask, "mini", own=False, **GO) is None and again.do(ask, "mini", own=False, **GO) is None and again.files()[MODEL]["disk_bytes"] == 1000 + MARK
    assert again.gone() and (again.seen() or again.gone() == []) and removals(tmp_path, models)[0].gone() == []
    assert again.do({**ask, "id": "b" * 32}, "", own=True, **GO)["freed_bytes"] == 1000 + MARK and again.gone() == []  # its owner's own ask is no news
    now[0] += 90000
    again.do({**ask, "id": "c" * 32, "model": OTHER}, "", own=True, **GO)
    assert set(again.files()) == {OTHER}  # what became of an ask is told for a day
    if sys.platform != "win32":
        assert stat.S_IMODE((tmp_path / "removals.json").stat().st_mode) == 0o600


@pytest.mark.parametrize("change, more, folder, why", [
    ({"left_s": 0}, {}, True, "expired"), ({"left_s": -5.0}, {}, True, "expired"), ({"model": "someone/else"}, {}, True, "unknown_model"), ({"model": "../../x"}, {}, True, "unknown_model"),
    ({}, {"in_use": lambda name: "this machine's own settings name it"}, True, "own_use"), ({}, {}, False, "own_folder"), ({}, {"drop": lambda name: False}, True, "in_use")])
def test_an_ask_that_is_not_to_be_done_changes_nothing_and_says_why(tmp_path, models, change, more, folder, why):
    kept_, _, said = removals(tmp_path, models if folder else None)
    before = left(models)
    how = kept_.do({"id": "a" * 32, "model": MODEL, "left_s": 50.0, **change}, "mini", own=False, **{**GO, **more})
    assert (how["state"], how["why"], how["freed_bytes"]) == ("failed", why, 0) and how["words"] and left(models) == before and kept_.gone() == [] and "kept" in said[-1]
    assert kept_.do({"id": "a" * 32, "model": MODEL, "left_s": 50.0}, "mini", own=False, **GO) is None  # nor later, by the same ask
    assert ("someone/else" in str(kept_.files())) is False


def test_the_driver_waits_for_each_machine_it_asked_and_then_says_it_did_not_answer(tmp_path, models):
    driver, now, _ = removals(tmp_path, models)
    ask = driver.ask(MODEL, "mini", ["pc", "laptop"])
    assert len(ask["id"]) == 32 and standing(tmp_path / "removals.json", now[0]) == [{**{k: ask[k] for k in ("id", "model", "machines")}, "left_s": 60.0}]
    waits = driver.awaited({"pc": {"model_files": {}}})
    assert {m: w[MODEL]["state"] for m, w in waits.items()} == {"pc": "waiting", "laptop": "waiting"}
    done = {"pc": {"model_files": {MODEL: {"disk_bytes": 0, "removal": {"state": "done", "id": ask["id"]}}}}}
    assert set(m for m, w in driver.awaited(done).items() if w) == {"laptop"}
    now[0] += 61
    assert standing(tmp_path / "removals.json", now[0]) == [] and driver.awaited(done)["laptop"][MODEL]["state"] == "waiting"
    now[0] += 30
    late = driver.awaited(done)["laptop"][MODEL]
    assert (late["state"], late["why"]) == ("failed", "expired")
    second = driver.ask(MODEL, "mini", ["pc"])
    assert second["id"] != ask["id"] and driver.awaited(done)["pc"][MODEL]["state"] == "waiting"  # what it said of the ask before is no answer


def test_what_a_driver_says_is_taken_only_where_it_is_whole():
    whole = {"id": "a" * 32, "model": MODEL, "left_s": 5}
    assert asks_said([whole]) == [{**whole, "left_s": 5.0}]
    for wrong in (None, "x", {}, [None], [{}], [{**whole, "id": "short"}], [{**whole, "id": 7}], [{**whole, "model": None}], [{**whole, "left_s": "5"}], [{**whole, "left_s": True}]):
        assert asks_said(wrong) == []


def test_what_came_of_a_download_called_off_goes_by_the_same_way(tmp_path):
    from fjotur.host.delete_files import delete_part

    folder = tmp_path / "a folder its owner named"
    folder.mkdir()
    part = folder / "m.npz.partial"
    delete_part(part)  # (none there)
    delete_part(tmp_path / "no folder" / "m.npz.partial")
    part.write_bytes(b"half")
    delete_part(part)
    assert not part.exists()
    if sys.platform == "win32":
        return
    precious = tmp_path / "precious"
    precious.write_text("mine")
    part.symlink_to(precious)
    with pytest.raises(Kept):
        delete_part(part)
    assert precious.read_text() == "mine" and part.is_symlink()
    (tmp_path / "a link").symlink_to(folder)
    with pytest.raises(Kept) as why:
        delete_part(tmp_path / "a link" / "m.npz.partial")
    assert why.value.code == "link"


@pytest.mark.skipif(sys.platform != "win32", reason="a junction is Windows' own")
def test_a_real_junction_is_not_gone_through(models, tmp_path):
    import subprocess

    (models / "whole").rename(tmp_path / "elsewhere")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(models / "whole"), str(tmp_path / "elsewhere")], check=True, capture_output=True)
    before = left(tmp_path / "elsewhere")
    with pytest.raises(Kept) as why:
        delete(models, pins()[MODEL])
    assert why.value.code == "link" and left(tmp_path / "elsewhere") == before


def test_a_file_that_is_open_is_deleted_or_said_to_be_in_use(models):
    """As a unit has its model's file open: Windows keeps such a file, and the others go on."""
    with open(models / "whole" / (MODEL.replace("/", "--") + ".npz"), "rb") as reading:
        if sys.platform == "win32":
            with pytest.raises(Kept) as why:
                delete(models, pins()[MODEL])
            assert why.value.code == "in_use" and reading.read(1) == b"n"
        else:
            assert delete(models, pins()[MODEL]) == ALL and reading.read(1) == b"n"
