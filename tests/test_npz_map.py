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
