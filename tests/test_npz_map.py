import pytest

np = pytest.importorskip("numpy")  # the engine's extra: where it is not installed there is nothing to map

from fjotur.npz_map import NotMappable, mapped  # noqa: E402


def test_an_array_is_mapped_where_it_lies_in_the_npz_and_reads_as_it_was_saved(tmp_path):
    steps = np.random.default_rng(1).integers(0, 256, size=(1000, 4, 16), dtype=np.uint8)
    m = np.random.default_rng(2).integers(-32768, 32767, size=(1000, 4), dtype=np.int16)
    np.savez(tmp_path / "model.npz", **{"3.table.steps": steps, "3.table.m": m, "shape": np.array([4, 8])})
    got = mapped(tmp_path / "model.npz", "3.table.steps")
    assert isinstance(got, np.memmap) and got.shape == steps.shape and got.dtype == np.uint8
    assert np.array_equal(got[[5, 999, 0]], steps[[5, 999, 0]])  # rows read as they are asked for
    assert np.array_equal(mapped(tmp_path / "model.npz", "3.table.m"), m)
    with pytest.raises(ValueError):
        got[0, 0, 0] = 1  # read-only


def test_a_compressed_or_missing_array_is_refused_not_read_whole(tmp_path):
    np.savez_compressed(tmp_path / "small.npz", a=np.zeros(10))
    with pytest.raises(NotMappable, match="compressed"):
        mapped(tmp_path / "small.npz", "a")
    np.savez(tmp_path / "plain.npz", a=np.zeros(10))
    with pytest.raises(NotMappable, match="no array b"):
        mapped(tmp_path / "plain.npz", "b")


def test_a_member_with_a_zip64_header_is_found_by_its_own_header(tmp_path):
    """Arrays past 4 GiB are written with zip64 fields in their local header, which the central directory does not
    repeat: the data starts after the header's own extra field."""
    import zipfile

    a = np.arange(10, dtype=np.int64)
    with zipfile.ZipFile(tmp_path / "x.npz", "w", zipfile.ZIP_STORED) as z:
        with z.open("first.npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.zeros(3000, dtype=np.uint8))
        with z.open("a.npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, a)
    assert np.array_equal(mapped(tmp_path / "x.npz", "a"), a)
    assert np.array_equal(np.load(tmp_path / "x.npz")["a"], a)

def test_a_header_said_a_thousand_times_is_worked_out_once_and_each_array_is_still_its_own(tmp_path, monkeypatch):
    from fjotur import npz_map

    wanted = {f"{n}.w": np.full((3, 4), n, np.int16) for n in range(50)} | {"by columns": np.asfortranarray(np.arange(6, dtype=np.int32).reshape(2, 3))}
    np.savez(tmp_path / "m.npz", **wanted)
    npz_map._read.cache_clear()
    found = npz_map.mapped_together(tmp_path / "m.npz", wanted)
    assert all(np.array_equal(found[name], wanted[name]) and found[name].dtype == wanted[name].dtype for name in wanted)
    assert npz_map._read.cache_info().misses == 2
    with np.load(tmp_path / "m.npz") as arrays:
        assert [npz_map.first_of(arrays, f"{n}.w") for n in range(50)] == [(np.dtype(np.int16), (3, 4), n) for n in range(50)] == [npz_map.first_of(wanted, f"{n}.w") for n in range(50)]


@pytest.mark.parametrize("cut", ["ends in its length", "ends in its header", "says it is a gigabyte long", "another version"])
def test_a_header_that_ends_early_or_says_too_much_is_refused(cut):
    import io

    from fjotur.npz_map import header

    whole = io.BytesIO()
    np.lib.format.write_array(whole, np.arange(4), version=(2, 0))
    said = whole.getvalue()
    bad = {"ends in its length": said[:9], "ends in its header": said[:40], "says it is a gigabyte long": said[:8] + (1 << 30).to_bytes(4, "little") + said[12:],
           "another version": said[:6] + bytes([3, 0]) + said[8:]}[cut]
    with pytest.raises(ValueError):
        header(io.BytesIO(bad))
    at = io.BytesIO(said)
    assert header(at)[0] == (4,) and np.array_equal(np.frombuffer(at.read(), np.int64), np.arange(4))


def test_what_is_kept_of_a_header_is_of_plain_numbers_and_a_number_that_is_not_there_is_not_made_up(tmp_path):
    from fjotur.npz_map import first_of, mapped_together

    np.savez(tmp_path / "m.npz", records=np.zeros(3, dtype=[("a", np.int8)]), none=np.zeros(0, np.int32), part=np.float32([1.5]))
    with pytest.raises(NotMappable):
        mapped_together(tmp_path / "m.npz", ["records"])
    with np.load(tmp_path / "m.npz") as arrays:
        with pytest.raises(ValueError):
            first_of(arrays, "records")
        assert first_of(arrays, "none") == (np.dtype(np.int32), (0,), None) and first_of(arrays, "part") == (np.dtype(np.float32), (1,), None)


def test_an_array_said_to_be_larger_than_64_bits_count_is_no_small_one(tmp_path):
    import io
    import zipfile

    head = io.BytesIO()
    np.lib.format.write_array_header_1_0(head, {"descr": "|u1", "fortran_order": False, "shape": (2**32, 2**32)})
    with zipfile.ZipFile(tmp_path / "x.npz", "w", zipfile.ZIP_STORED) as z:
        z.writestr("a.npy", head.getvalue())
    with pytest.raises(NotMappable, match="not a model's"):
        mapped(tmp_path / "x.npz", "a")
