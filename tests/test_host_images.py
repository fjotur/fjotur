import os

from fjotur.engines.whole.image_format import MAGIC, VERSION
from fjotur.host.images import Images, image_of, wanted

LAID = MAGIC + VERSION.to_bytes(8, "little")  # what a model laid out by this build begins with

GIB = 2**30


def model(tmp_path, name="m.npz", size=1000):
    path = tmp_path / name
    path.write_bytes(b"x" * size)
    return path


def test_a_model_is_laid_out_once_its_numbers_are_here_and_not_again_until_they_change(tmp_path):
    numbers, laid, said = model(tmp_path), [], []

    def lay(path):
        laid.append(path)
        image_of(path).write_bytes(LAID)

    images = Images(lay, lambda folder: 100 * GIB, 64 * GIB, lambda: False, said.append)
    assert images.step([numbers]) == [numbers] and laid == [numbers] and not wanted(numbers)
    assert images.step([numbers]) == [] and len(laid) == 1
    later = image_of(numbers).stat().st_mtime_ns + 10**9
    os.utime(numbers, ns=(later, later))  # its numbers changed after it was laid out
    assert wanted(numbers) and images.step([numbers]) == [numbers]


def test_not_while_the_owner_uses_the_machine_and_not_without_the_memory_or_the_disk(tmp_path):
    numbers, said = model(tmp_path, size=4000), []
    held = [True]
    images = Images(lambda path: image_of(path).write_bytes(LAID), lambda folder: 100 * GIB, 64 * GIB, lambda: held[0], said.append)
    assert images.step([numbers]) == [] and wanted(numbers)  # next time
    held[0] = False
    assert images.step([numbers]) == [numbers]
    big = model(tmp_path, "big.npz", size=10)
    small_machine = Images(lambda path: None, lambda folder: 100 * GIB, 4 * GIB, lambda: False, said.append)
    small_machine.memory = 1 * GIB  # too little for anything with the system's share
    assert small_machine.step([big]) == [] and "memory" in small_machine.why_not[str(big)]
    full_disk = Images(lambda path: None, lambda folder: 0, 64 * GIB, lambda: False, said.append)
    assert full_disk.step([big]) == [] and "disk" in full_disk.why_not[str(big)]
    full_disk.step([big])
    assert sum("big.npz" in line for line in said) == 2  # each reason said once


def test_one_that_fails_is_said_and_not_tried_again_and_the_next_model_is(tmp_path):
    bad, good, said, laid = model(tmp_path, "bad.npz"), model(tmp_path, "good.npz"), [], []

    def lay(path):
        if path.name == "bad.npz":
            raise RuntimeError("NOT USED")
        laid.append(path)
        image_of(path).write_bytes(LAID)

    images = Images(lay, lambda folder: 100 * GIB, 64 * GIB, lambda: False, said.append)
    assert images.step([bad, good]) == [good] and "failed" in images.why_not[str(bad)]
    assert images.step([bad, good]) == [] and laid == [good]


def test_what_is_about_to_be_laid_out_is_said_so_that_a_unit_waits_for_it_and_for_nothing_else(tmp_path):
    bad, good, held = model(tmp_path, "bad.npz"), model(tmp_path, "good.npz"), [False]

    def lay(path):
        if path.name == "bad.npz":
            raise RuntimeError("a mixture of experts is not written as one file yet")
        image_of(path).write_bytes(LAID)

    images = Images(lay, lambda folder: 100 * GIB, 64 * GIB, lambda: held[0], lambda line: None)
    assert images.coming([tmp_path / "gone.npz", bad, good]) == bad
    images.step([bad])
    assert images.coming([bad]) is None and images.coming([bad, good]) == good  # one that failed is not waited for
    held[0] = True
    assert images.coming([good]) is None  # it would not be laid out now: a unit does not wait for the owner to leave
    held[0] = False
    images.step([good])
    assert images.coming([bad, good]) is None
    late = model(tmp_path, "late.npz")
    for short in (Images(lay, lambda folder: 0, 64 * GIB, lambda: False, lambda line: None), Images(lay, lambda folder: 100 * GIB, GIB, lambda: False, lambda line: None)):
        assert short.coming([late]) is None


def test_one_laid_out_by_another_version_of_the_core_is_laid_out_again_by_itself(tmp_path):
    numbers, laid = model(tmp_path), []

    def lay(path):
        laid.append(path)
        image_of(path).write_bytes(LAID)

    older = image_of(numbers)
    older.write_bytes(MAGIC + (VERSION - 1).to_bytes(8, "little"))  # newer than its numbers, but of the layout before
    assert wanted(numbers)
    assert Images(lay, lambda folder: 100 * GIB, 64 * GIB, lambda: False, lambda line: None).step([numbers]) == [numbers]
    assert not wanted(numbers)
    older.write_bytes(b"not one at all")
    assert wanted(numbers)


def test_the_layout_program_is_stopped_with_the_host_and_its_half_written_file_goes(tmp_path):
    import sys
    import threading
    import time

    import pytest

    from fjotur.host.images import Laying, end_one

    numbers = model(tmp_path)
    half = image_of(numbers).with_name(image_of(numbers).name + ".4242")
    started = tmp_path / "started"
    program = f"import pathlib, time; pathlib.Path({str(half)!r}).write_bytes(b'x'); pathlib.Path({str(started)!r}).touch(); time.sleep(60)"
    laying = Laying(lambda path: [sys.executable, "-c", program], end_one)
    failed = []

    def lay():
        try:
            laying(numbers)
        except RuntimeError as error:
            failed.append(str(error))

    thread = threading.Thread(target=lay)
    thread.start()
    for _ in range(200):
        if started.exists():
            break
        time.sleep(0.05)
    assert half.exists()
    began = time.monotonic()
    laying.stop()
    thread.join(10)
    assert not thread.is_alive() and time.monotonic() - began < 10
    assert failed == ["the host stopped before it was done"] and not half.exists()
    with pytest.raises(RuntimeError, match="stopping"):
        laying(numbers)  # nothing is laid out after


def test_the_layout_program_says_why_it_failed(tmp_path):
    import sys

    import pytest

    from fjotur.host.images import Laying, end_one

    numbers = model(tmp_path)
    Laying(lambda path: [sys.executable, "-c", "print('laid out; mapped')"], end_one)(numbers)
    with pytest.raises(RuntimeError, match="NOT USED"):
        Laying(lambda path: [sys.executable, "-c", "print('laid out; NOT USED')"], end_one)(numbers)
    with pytest.raises(RuntimeError, match="no room"):
        Laying(lambda path: [sys.executable, "-c", "import sys; sys.exit('no room')"], end_one)(numbers)
