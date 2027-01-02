import hashlib
import io
import json
import urllib.error

import pytest

from fjotur.models import catalog
from fjotur.models.fetch import FetchError, Mismatch, NoRoom, Pinned, Stopped, adopt, fetch, verified
from fjotur.models.huggingface import HuggingFace

DATA = bytes(range(256)) * 4096  # 1 MiB
PIN = Pinned("model.bin", len(DATA), hashlib.sha256(DATA).hexdigest())
PLENTY = lambda folder: 10 * 2**30  # noqa: E731


class Fake:
    """A source that serves ``data`` in small pieces, and can drop the connection after some bytes each time."""

    def __init__(self, data=DATA, drop_after=None, name="fake"):
        self.data, self.drop_after, self.name, self.asked = data, drop_after, name, []

    def read(self, path, offset):
        self.asked.append(offset)
        sent = 0
        for at in range(offset, len(self.data), 65536):
            if self.drop_after is not None and sent >= self.drop_after:
                raise ConnectionResetError("dropped")
            piece = self.data[at : at + 65536]
            sent += len(piece)
            yield piece


def test_whole_file_is_verified_and_marked(tmp_path):
    into = tmp_path / "m" / "model.bin"
    seen = []
    fetch(PIN, into, [Fake()], free=PLENTY, progress=seen.append)
    assert into.read_bytes() == DATA and verified(into, PIN) and seen[-1] == len(DATA)
    assert not (tmp_path / "m" / "model.bin.partial").exists()
    source = Fake()
    fetch(PIN, into, [source], free=PLENTY)  # already there: nothing asked
    assert source.asked == []


def test_dropped_connections_resume_where_they_stopped(tmp_path):
    into = tmp_path / "model.bin"
    source = Fake(drop_after=300_000)
    fetch(PIN, into, [source], free=PLENTY)
    assert into.read_bytes() == DATA
    assert source.asked[0] == 0 and all(b > a for a, b in zip(source.asked, source.asked[1:]))


def test_a_later_fetch_goes_on_from_what_an_earlier_one_kept(tmp_path):
    into = tmp_path / "model.bin"
    with pytest.raises(Stopped):
        n = {"seen": 0}
        fetch(PIN, into, [Fake()], free=PLENTY, stop=lambda: n.__setitem__("seen", n["seen"] + 1) or n["seen"] > 5)
    kept = (tmp_path / "model.bin.partial").stat().st_size
    assert 0 < kept < len(DATA)
    source = Fake()
    fetch(PIN, into, [source], free=PLENTY)
    assert source.asked == [kept] and into.read_bytes() == DATA


def test_a_flipped_byte_is_not_kept_and_the_next_source_is_asked(tmp_path):
    bad = bytearray(DATA)
    bad[123_456] ^= 1
    into = tmp_path / "model.bin"
    fetch(PIN, into, [Fake(bytes(bad), name="bad"), Fake(name="good")], free=PLENTY)
    assert into.read_bytes() == DATA
    with pytest.raises(FetchError, match="not the pinned"):
        fetch(PIN, tmp_path / "other.bin", [Fake(bytes(bad), name="bad")], free=PLENTY)
    assert not (tmp_path / "other.bin").exists() and not (tmp_path / "other.bin.partial").exists()


def test_a_source_that_keeps_failing_is_given_up_in_words(tmp_path):
    with pytest.raises(FetchError, match="kept for next time"):
        fetch(PIN, tmp_path / "model.bin", [Fake(drop_after=0)], free=PLENTY)


def test_no_room_is_said_before_anything_is_downloaded(tmp_path):
    source = Fake()
    with pytest.raises(NoRoom, match="GiB free"):
        fetch(PIN, tmp_path / "model.bin", [source], free=lambda folder: 2**30)
    assert source.asked == []


def test_a_file_put_there_by_hand_is_adopted_when_it_is_the_pinned_one(tmp_path):
    into = tmp_path / "model.bin"
    into.write_bytes(DATA)
    assert adopt(into, PIN) and verified(into, PIN)
    other = tmp_path / "other.bin"
    other.write_bytes(DATA[:-1] + b"x")
    assert not adopt(other, PIN) and not verified(other, PIN)
    source = Fake()
    fetch(PIN, into, [source], free=PLENTY)
    assert source.asked == []


class Response(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status


def test_hugging_face_asks_from_the_offset_and_copes_with_a_server_that_ignores_it():
    asked = []

    def ranged(request, timeout):
        asked.append((request.full_url, request.get_header("Range")))
        start = int(request.get_header("Range")[6:-1]) if request.get_header("Range") else 0
        return Response(DATA[start:], 206 if start else 200)

    source = HuggingFace("org/m", "a" * 40, opener=ranged)
    assert b"".join(source.read("model.bin", 1000)) == DATA[1000:]
    assert asked == [("https://huggingface.co/org/m/resolve/" + "a" * 40 + "/model.bin", "bytes=1000-")]
    ignoring = HuggingFace("org/m", "a" * 40, opener=lambda request, timeout: Response(DATA, 200))
    assert b"".join(ignoring.read("model.bin", 70_000)) == DATA[70_000:]


def test_hugging_face_says_a_login_is_needed_and_does_not_retry_it(tmp_path):
    def refused(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    with pytest.raises(FetchError, match="login"):
        fetch(PIN, tmp_path / "model.bin", [HuggingFace("org/gated", "a" * 40, opener=refused)], free=PLENTY)


def test_the_shipped_catalog_pins_commits_and_each_role_gets_its_own_files(tmp_path):
    models = catalog.shipped()
    assert models, "the app ships with models pinned"
    for model in models.values():
        assert len(model.original.revision) == 40 and model.whole is not None
        assert model.whole_from is not None and len(model.whole_from.revision) == 40, f"{model.name}: a new machine has nowhere to download its whole-number file from"
        assert all(len(f.sha256) == 64 for f in (*model.files, model.whole))
    model = models["Qwen/Qwen2.5-1.5B-Instruct"]
    shelf = catalog.Shelf(tmp_path)
    front = catalog.needs(model, catalog.FRONT, shelf, lambda origin: [])
    assert {w.file.path for w in front} >= {"config.json", "tokenizer.json"} and not any(w.file.path.endswith(".safetensors") for w in front)
    (whole,) = catalog.needs(model, catalog.WHOLE, shelf, lambda origin: [])
    assert whole.into == tmp_path / "whole" / "Qwen--Qwen2.5-1.5B-Instruct.npz"
    assert any(w.file.path.endswith(".safetensors") for w in catalog.needs(model, catalog.WEIGHTS, shelf, lambda origin: []))


def test_a_catalog_entry_changes_its_fingerprint():
    entry = {"layers": 2, "original": {"repo": "o/m", "revision": "a" * 40, "files": {"config.json": {"size": 1, "sha256": "b" * 64}}}}
    one = catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"]
    entry["original"]["files"]["config.json"]["sha256"] = "c" * 64
    two = catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"]
    assert one.fingerprint != two.fingerprint


def test_where_the_whole_number_file_comes_from_is_not_part_of_the_fingerprint():
    entry = {"layers": 2, "original": {"repo": "o/m", "revision": "a" * 40, "files": {}},
             "whole": {"path": "o--m.npz", "size": 3, "sha256": "d" * 64}}
    bare = catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"]
    entry["whole"] |= {"repo": "g/m-integer", "revision": "e" * 40}
    sourced = catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"]
    assert sourced.whole_from == catalog.Origin("g/m-integer", "e" * 40) and bare.whole_from is None
    assert sourced.fingerprint == bare.fingerprint
    entry["whole"]["sha256"] = "f" * 64
    assert catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"].fingerprint != bare.fingerprint


def test_a_model_written_its_own_way_says_so_and_its_text_files_may_be_another_model_s(tmp_path):
    from fjotur.host.__main__ import front_words

    entry = {"layers": 40, "chat_format": "qwen4",
             "original": {"repo": "o/same-vocabulary", "revision": "a" * 40,
                          "files": {"tokenizer.json": {"size": 1, "sha256": "b" * 64}}},
             "whole": {"path": "o--m.npz", "size": 3, "sha256": "d" * 64}}
    model = catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"]
    plain = catalog.parse(json.dumps({"models": {"o/m": {k: v for k, v in entry.items() if k != "chat_format"}}}))["o/m"]
    assert model.chat_format == "qwen4" and plain.chat_format is None
    assert model.fingerprint != plain.fingerprint  # how it is written is part of what the pool agrees on
    shelf = catalog.Shelf(tmp_path)
    assert [w.file.path for w in catalog.needs(model, catalog.FRONT, shelf, lambda origin: [])] == ["tokenizer.json"]
    with pytest.raises(ValueError, match="no weights in this catalog"):
        catalog.needs(model, catalog.WEIGHTS, shelf, lambda origin: [])
    assert front_words(model, "/text") == ["--text-files", "o/m=/text", "--chat-format", "o/m=qwen4"]
    assert front_words(plain, "/text") == ["--text-files", "o/m=/text"]


# Models whose whole-number files have a table of turnings for fewer positions than 8,192, and for how many.
SHORT_FILES = {"Qwen/Qwen2.5-14B-Instruct": 2048, "Qwen/Qwen2.5-32B-Instruct": 2048}


def test_every_pinned_model_says_how_long_a_request_may_be_and_none_is_short_but_where_its_file_is():
    """One that says nothing is served for the front's 2,048 positions: a few turns fill it, and no coding tool starts."""
    said = {name: model.context for name, model in catalog.shipped().items()}
    assert not [name for name, context in said.items() if context is None], "give the entry a context: the most its file has positions for, up to 8,192 or more"
    assert {name: context for name, context in said.items() if context < 8192} == SHORT_FILES


def test_what_is_said_of_writing_code_with_a_model_is_no_part_of_which_model_it_is():
    entry = {"layers": 2, "original": {"repo": "o/m", "revision": "a" * 40, "files": {}}}
    of = lambda *said: catalog.parse(json.dumps({"models": {f"o/m{i}": {**entry, **more} for i, more in enumerate(said)}}))  # noqa: E731
    models = of({}, {"coding": "no"}, {"coding": "recommended"})
    assert [m.coding for m in models.values()] == [None, "no", "recommended"]
    assert len({m.fingerprint for m in models.values()}) == 1  # a pool with machines on versions that say otherwise goes on
    with pytest.raises(ValueError, match="coding is one of no, recommended"):
        of({"coding": "yes"})
    with pytest.raises(ValueError, match="one model at most is recommended"):
        of({"coding": "recommended"}, {"coding": "recommended"})


def test_that_a_model_is_slow_without_a_card_is_no_part_of_which_model_it_is():
    entry = {"layers": 2, "original": {"repo": "o/m", "revision": "a" * 40, "files": {}}}
    of = lambda more: catalog.parse(json.dumps({"models": {"o/m": {**entry, **more}}}))["o/m"]  # noqa: E731
    assert of({"slow_without_card": True}).fingerprint == of({}).fingerprint


def test_the_models_that_say_something_of_writing_code_are_those_tried():
    said = {name: model.coding for name, model in catalog.shipped().items() if model.coding is not None}
    assert said == {"Qwen/Qwen2.5-0.5B-Instruct": "no", "Qwen/Qwen2.5-1.5B-Instruct": "no", "Qwen/Qwen4-35B-A3B": "recommended"}


def test_every_pinned_model_names_its_weights_and_the_two_ways_cannot_be_taken_for_each_other():
    from fjotur.models import catalog

    shipped = catalog.shipped()
    for name, model in shipped.items():
        said = model.weights_digest()
        if model.whole is not None:
            assert said == "whole:" + model.whole.sha256, name
        elif any(model.is_weights(f) for f in model.files):
            assert said.startswith("files:") and len(said) == len("files:") + 64, name
    split = next(m for m in shipped.values() if any(m.is_weights(f) for f in m.files))
    bare = catalog.Model(split.name, split.layers, split.original, split.files)
    changed = catalog.Model(split.name, split.layers, split.original,
                            tuple(catalog.Pinned(f.path, f.size, "0" * 64) if bare.is_weights(f) else f for f in split.files))
    assert bare.weights_digest() != changed.weights_digest()  # another file under the same name: other weights
    reordered = catalog.Model(split.name, split.layers, split.original, tuple(reversed(split.files)))
    assert reordered.weights_digest() == bare.weights_digest()  # the order they are listed in says nothing
    assert catalog.Model(split.name, split.layers, split.original, ()).weights_digest() is None


def test_what_a_file_has_read_from_the_disk_is_not_memory_and_no_part_of_which_model_it_is():
    entry = {"layers": 2, "original": {"repo": "o/m", "revision": "a" * 40, "files": {"config.json": {"size": 1, "sha256": "b" * 64}}},
             "whole": {"path": "o--m.npz", "size": 1000, "sha256": "d" * 64}}
    of = lambda **more: catalog.parse(json.dumps({"models": {"o/m": {**entry, "whole": {**entry["whole"], **more}}}}))["o/m"]  # noqa: E731
    all_of_it, part = of(), of(in_memory=600)
    assert part.fingerprint == all_of_it.fingerprint and part.whole == all_of_it.whole  # a pool with older machines goes on
    assert all_of_it.held(all_of_it.whole) == 1000 and part.held(part.whole) == 600 and part.held(part.files[0]) == 1
    for wrong in (0, -1, 1001):
        with pytest.raises(ValueError, match="held in memory"):
            of(in_memory=wrong)


def test_the_models_with_a_table_read_from_the_disk_say_what_they_hold():
    models = catalog.shipped()
    gib = {name: round(model.held(model.whole) / 2**30, 1) for name, model in models.items() if model.in_memory is not None}
    assert gib == {"Qwen/Qwen4-35B-A3B": 17.6, "Qwen/Qwen4-35B-A3B-4bit": 22.4}  # of files of 28.3 and 35.5


def test_how_much_of_a_file_is_held_is_read_from_the_file_as_it_is_pinned(tmp_path):
    np = pytest.importorskip("numpy")

    from fjotur.models.pin import in_memory_of

    arrays = {"embed.w": np.zeros(500, np.int8), "1.table.sizes": np.zeros(4, np.int64)}
    np.savez(tmp_path / "plain.npz", **arrays)
    np.savez(tmp_path / "tabled.npz", **arrays, **{"1.table.five": np.zeros(9000, np.uint8), "1.table.m": np.zeros(1000, np.uint8)})
    assert in_memory_of(tmp_path / "plain.npz") is None
    whole = (tmp_path / "tabled.npz").stat().st_size
    assert whole - 10_300 < in_memory_of(tmp_path / "tabled.npz") < whole - 10_000


def test_a_retired_model_keeps_its_fingerprint_and_its_files_and_names_one_still_offered():
    entry = {"layers": 2, "original": {"repo": "o/m", "revision": "a" * 40, "files": {"config.json": {"size": 1, "sha256": "b" * 64}}}}
    of = lambda **models: catalog.parse(json.dumps({"models": {f"o/{name}": {**entry, **more} for name, more in models.items()}}))  # noqa: E731
    before, after = of(old={}, new={}), of(old={"retired": {"instead": "o/new"}}, new={})
    assert after["o/old"].instead == "o/new" and after["o/old"].files == before["o/old"].files
    assert after["o/old"].fingerprint == before["o/old"].fingerprint  # machines on versions before and after go on together
    assert catalog.offered(after) == ["o/new"] and catalog.offered(before) == ["o/new", "o/old"]
    for wrong in ({"instead": "o/none"}, {"instead": "o/old"}, {"instead": "o/older"}):
        with pytest.raises(ValueError, match="retired"):
            of(old={"retired": wrong}, older={"retired": {"instead": "o/new"}}, new={})
    with pytest.raises(KeyError):
        of(old={"retired": {}}, new={})


def test_no_model_a_new_pool_is_given_unless_told_is_retired():
    from fjotur.setup import DEFAULT_MODEL, DEFAULTS_BY_LENDABLE

    assert {DEFAULT_MODEL, *(name for _, name in DEFAULTS_BY_LENDABLE)} <= set(catalog.offered(catalog.shipped()))


def test_what_is_set_by_hand_in_an_entry_is_kept_when_it_is_pinned_again():
    from importlib import resources

    from fjotur.models import pin

    shipped = json.loads(resources.files("fjotur.models").joinpath("catalog.json").read_text(encoding="utf-8"))["models"]
    made_by_pinning = {"layers", "original", "whole", "guessing"}
    assert {field for entry in shipped.values() for field in entry} - made_by_pinning <= set(pin.KEPT)
