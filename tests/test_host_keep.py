import hashlib
import json
import threading

from fjotur.host.keep import Keeper, cache_folder, with_weights
from fjotur.host.supervise import Supervisor
from fjotur.models import catalog

WHOLE = b"whole numbers" * 1000
TEXT = b'{"model_type": "qwen2"}'


def _catalog():
    entry = {"layers": 2,
             "original": {"repo": "o/m", "revision": "a" * 40,
                          "files": {"config.json": {"size": len(TEXT), "sha256": hashlib.sha256(TEXT).hexdigest()},
                                    "model.safetensors": {"size": 10, "sha256": "f" * 64}}},
             "whole": {"path": "m.npz", "repo": "o/m-whole", "revision": "b" * 40, "size": len(WHOLE), "sha256": hashlib.sha256(WHOLE).hexdigest()}}
    return catalog.parse(json.dumps({"models": {"o/m": entry}}))


class Files:
    name = "files"

    def __init__(self, files, fail=0):
        self.files, self.fail, self.asked = files, fail, []

    def read(self, path, offset):
        self.asked.append(path)
        if self.fail:
            self.fail -= 1
            raise ConnectionResetError("down")
        yield self.files[path][offset:]


def _keeper(tmp_path, source, clock=lambda: 0.0):
    said = []
    return Keeper(_catalog(), catalog.Shelf(tmp_path), lambda origin: [source], lambda folder: 10 * 2**30, say=said.append, clock=clock), said


def _wait(done):
    for _ in range(500):
        if done():
            return
        threading.Event().wait(0.01)


def _until(keeper, done):
    thread = threading.Thread(target=keeper.run, daemon=True)
    thread.start()
    _wait(done)
    keeper.stop()
    thread.join(5)


def test_each_role_gets_its_own_files_and_is_ready_only_when_they_are_verified(tmp_path):
    source = Files({"config.json": TEXT, "m.npz": WHOLE})
    keeper, said = _keeper(tmp_path, source)
    keeper.want("o/m", catalog.FRONT)
    keeper.want("o/m", catalog.WHOLE)
    assert not keeper.ready("o/m", catalog.FRONT) and keeper.snapshot()["o/m"]["whole"]["state"] == "waiting"
    _until(keeper, lambda: keeper.ready("o/m", catalog.FRONT) and keeper.ready("o/m", catalog.WHOLE))
    assert keeper.ready("o/m", catalog.WHOLE) and keeper.ready("o/m", catalog.FRONT)
    assert "model.safetensors" not in source.asked  # the front needs no weights
    assert (tmp_path / "whole" / "o--m.npz").read_bytes() == WHOLE
    assert keeper.where("o/m", catalog.FRONT) == tmp_path / "original" / "o--m" / ("a" * 40)
    snap = keeper.snapshot()["o/m"]["whole"]
    assert snap["state"] == "ready" and snap["done_bytes"] == snap["total_bytes"] == len(WHOLE)
    # a keeper started again finds them whole without asking anyone
    again, _ = _keeper(tmp_path, Files({}))
    again.want("o/m", catalog.WHOLE)
    assert again.ready("o/m", catalog.WHOLE)


def test_a_model_no_longer_kept_whose_files_are_whole_here_is_said_ready_for_the_page_to_offer_again(tmp_path):
    source = Files({"config.json": TEXT, "m.npz": WHOLE})
    keeper, _ = _keeper(tmp_path, source)
    keeper.want("o/m", catalog.FRONT)
    keeper.want("o/m", catalog.WHOLE)
    _until(keeper, lambda: keeper.ready("o/m", catalog.FRONT) and keeper.ready("o/m", catalog.WHOLE))
    assert keeper.on_disk() == {}  # kept: said by the snapshot
    other = Keeper({**_catalog(), "o/n": _catalog()["o/m"]}, catalog.Shelf(tmp_path), lambda origin: [source], lambda folder: 10 * 2**30)
    assert other.on_disk() == {}  # nothing kept yet: which roles this machine keeps is not known
    other.want("o/n", catalog.FRONT)
    other.want("o/n", catalog.WHOLE)
    found = other.on_disk()
    assert list(found) == ["o/m"] and set(found["o/m"]) == {"front", "whole"}
    assert found["o/m"]["whole"] == {"state": "ready", "done_bytes": len(WHOLE), "total_bytes": len(WHOLE), "error": None, "earlier": False}
    (tmp_path / "whole" / "o--m.npz.verified").unlink()  # not whole any more: not offered
    assert other.on_disk() == {}


def test_a_failed_download_is_said_and_tried_again_later(tmp_path):
    now = [0.0]
    source = Files({"m.npz": WHOLE}, fail=99)
    keeper, said = _keeper(tmp_path, source, clock=lambda: now[0])
    keeper.want("o/m", catalog.WHOLE)
    thread = threading.Thread(target=keeper.run, daemon=True)
    thread.start()
    _wait(lambda: keeper.snapshot()["o/m"]["whole"]["state"] == "failed")
    state = keeper.snapshot()["o/m"]["whole"]
    assert state["state"] == "failed" and "down" in state["error"]
    _wait(lambda: any(line.startswith("DOWNLOAD FAILED o/m") for line in said))  # said just after the state is set
    assert any(line.startswith("DOWNLOAD FAILED o/m") for line in said)
    source.fail, now[0] = 0, 10_000.0
    _wait(lambda: keeper.ready("o/m", catalog.WHOLE))
    keeper.stop()
    thread.join(5)
    assert keeper.ready("o/m", catalog.WHOLE)


def test_a_model_not_pinned_is_never_downloaded_by_name(tmp_path):
    source = Files({})
    keeper, _ = _keeper(tmp_path, source)
    keeper.want("someone/else", catalog.WHOLE)
    _until(keeper, lambda: False)
    state = keeper.snapshot()["someone/else"]["whole"]
    assert state["state"] == "unknown" and "not pinned" in state["error"] and source.asked == []
    # and one that is no longer said is forgotten, so that a pool cannot have ever more of them remembered
    keeper.want("o/m", catalog.WHOLE)
    for n in range(50):
        keeper.want_whole(f"someone/{n}")
        keeper.forget_unknown([f"someone/{n}"])
        assert set(keeper.snapshot()) <= {"o/m", f"someone/{n}"} and len(keeper._wanted) <= 2
    keeper.forget_unknown([])
    assert set(keeper.snapshot()) == {"o/m"} and not keeper.ready("someone/49", catalog.WHOLE)


def test_a_model_no_longer_wanted_is_no_longer_downloaded_and_what_is_whole_stays(tmp_path):
    source = Files({})
    keeper, _ = _keeper(tmp_path, source)
    keeper.want("o/m", catalog.WHOLE)
    keeper.drop("o/m")
    assert keeper.snapshot() == {} and not keeper._wanted
    keeper.want("o/m", catalog.WHOLE)
    key = ("o/m", catalog.WHOLE)
    keeper._set(key, state="downloading")  # as it is while its files come
    keeper.drop("o/m")
    assert key in keeper._wanted and key in keeper._dropped  # until who downloads it has stopped
    keeper.want("o/m", catalog.WHOLE)  # wanted again meanwhile: it goes on
    assert key not in keeper._dropped
    part, whole = keeper.where("o/m", catalog.WHOLE), keeper.where("o/m", catalog.WHOLE).with_name("another.npz")
    part.parent.mkdir(parents=True, exist_ok=True)
    whole.write_bytes(b"somebody's")
    part = part.with_name(part.name + ".partial")
    part.write_bytes(b"half")
    keeper.drop("nobody/has"), keeper.drop("o/m")
    assert part.exists()  # (its writer has not stopped yet)

    def stopped(file, into, sources, *, free, progress, stop):
        from fjotur.models.fetch import Stopped

        assert stop()
        raise Stopped("told to")

    import fjotur.host.keep as keep

    before, keep.fetch = keep.fetch, stopped
    try:
        keeper._get(*key)
    finally:
        keep.fetch = before
    assert keeper.snapshot() == {} and not keeper._wanted and not keeper._dropped
    assert not part.exists() and whole.read_bytes() == b"somebody's"  # what nobody would find goes; nothing else does
    keeper.want("o/m", catalog.WHOLE)
    part.write_bytes(b"half")
    keeper.drop("o/m")  # waiting or failed: at once
    assert not part.exists() and keeper.snapshot() == {}


def test_a_device_offers_only_the_models_it_is_given():
    args = ("--name", "x.card", "--weights", "a/1", "--engine", "whole", "--weights", "b/2")
    assert with_weights(args, ["b/2"]) == ("--name", "x.card", "--engine", "whole", "--weights", "b/2")
    assert with_weights(args, []) == ("--name", "x.card", "--engine", "whole")


def test_each_system_has_its_cache_folder():
    assert str(cache_folder("Darwin", {}, "/h")) == "/h/Library/Caches/fjotur"
    assert str(cache_folder("Windows", {"LOCALAPPDATA": "C:/L"}, "/h")).replace("\\", "/") == "C:/L/fjotur"
    assert str(cache_folder("Linux", {}, "/h")) == "/h/.cache/fjotur"


class Proc:
    def __init__(self, command):
        self.command, self.code, self.stdout, self.pid = command, None, iter(()), 1
        self.stdin = self

    def close(self):
        self.code = 0

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.code = -9


def test_a_worker_with_nothing_to_offer_waits_and_starts_with_its_new_command():
    started, said = [], []
    sup = Supervisor({"x.card": ["serve"]}, lambda command: started.append(command) or Proc(command), say=said.append, clock=lambda: 0.0)
    sup.set_command("x.card", None, "no model to offer until o/m is downloaded")
    sup.step()
    assert started == [] and sup.snapshot()["x.card"]["state"] == "waiting"
    sup.set_command("x.card", ["serve", "--weights", "o/m"], "offers o/m")
    sup.step()
    assert started == [["serve", "--weights", "o/m"]]
    sup.set_command("x.card", ["serve", "--weights", "o/m"], "offers o/m")  # the same: left running
    sup.step()
    assert len(started) == 1
    sup.set_command("x.card", ["serve", "--weights", "o/m", "--weights", "o/n"], "offers o/m, o/n")
    sup.step()
    assert started[-1][-1] == "o/n" and any(line.startswith("RESTARTING x.card") for line in said)
    sup.hold(["x.card"], "the owner is here")
    sup.set_command("x.card", ["serve"], "changed")  # held stays held
    sup.step()
    assert sup.snapshot()["x.card"]["state"] == "held" and started[-1][-1] == "o/n"


def test_a_model_pinned_anew_is_downloaded_beside_the_earlier_one_which_is_offered_until_it_is_switched(tmp_path):
    from fjotur.host.keep import staged_of

    earlier = tmp_path / "whole" / "o--m.npz"
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(b"an earlier version")
    earlier.with_name("o--m.npz.verified").write_text(json.dumps({"size": 18, "sha256": "0" * 64}))
    keeper, said = _keeper(tmp_path, Files({"m.npz": WHOLE}))
    keeper.want("o/m", catalog.WHOLE)
    assert keeper.ready("o/m", catalog.WHOLE) and not keeper.staged("o/m")  # the earlier one is offered meanwhile
    _until(keeper, lambda: keeper.staged("o/m"))
    assert keeper.staged("o/m") and keeper.ready("o/m", catalog.WHOLE)
    assert earlier.read_bytes() == b"an earlier version"  # untouched while a unit may read it
    assert staged_of(earlier).read_bytes() == WHOLE
    keeper.switch("o/m")
    assert earlier.read_bytes() == WHOLE and not staged_of(earlier).exists() and not keeper.staged("o/m")
    assert keeper.snapshot()["o/m"]["whole"]["state"] == "ready" and any(line.startswith("SWITCHED o/m") for line in said)
    again, _ = _keeper(tmp_path, Files({}))  # the mark beside it is the new one's
    again.want("o/m", catalog.WHOLE)
    assert again.snapshot()["o/m"]["whole"]["state"] == "ready"


def test_a_new_version_that_came_before_the_host_stopped_is_switched_when_it_starts_again(tmp_path):
    from fjotur.host.keep import staged_of

    earlier = tmp_path / "whole" / "o--m.npz"
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(b"an earlier version")
    earlier.with_name("o--m.npz.verified").write_text(json.dumps({"size": 18, "sha256": "0" * 64}))
    staged_of(earlier).write_bytes(WHOLE)
    staged_of(earlier).with_name("o--m.npz.next.verified").write_text(json.dumps({"size": len(WHOLE), "sha256": hashlib.sha256(WHOLE).hexdigest()}))
    keeper, _ = _keeper(tmp_path, Files({}))
    keeper.want("o/m", catalog.WHOLE)
    assert keeper.staged("o/m") and keeper.ready("o/m", catalog.WHOLE)
    keeper.switch("o/m")
    assert earlier.read_bytes() == WHOLE and keeper.snapshot()["o/m"]["whole"]["state"] == "ready"
