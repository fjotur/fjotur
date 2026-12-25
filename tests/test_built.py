"""The C side is kept, once built, in a folder of this user's own, and both the folder and the file are looked at
before anything is loaded from them (``engines.whole.built``)."""

import hashlib
import os
import pathlib
import shutil
import stat
import subprocess
import tempfile

import pytest

from fjotur.engines.whole import built

posix = pytest.mark.skipif(os.name == "nt", reason="a folder is opened and asked whose it is where the system has users' numbers and modes")


def the_c_side():
    """What builds it, for the tests that build: it reads numpy, which the folder's own rules do not, so those are
    looked at where numpy is not installed too."""
    pytest.importorskip("numpy")
    from fjotur.engines.whole import forward

    return forward


def mode(path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


@pytest.fixture
def mask():
    """Sets the mask new files are made under for a test, and puts back the one there was."""
    was = os.umask(0o022)
    os.umask(was)

    def set_to(now):
        os.umask(now)

    yield set_to
    os.umask(was)


@pytest.fixture(scope="module")
def built_once(tmp_path_factory):
    """The C side built once into a folder of its own: where it is kept, and the name it is kept under."""
    folder = tmp_path_factory.mktemp("kept") / "fjotur" / "built"
    the_c_side().build(keeping=lambda: keeper(folder)).arithmetic()
    (name,) = libraries(folder)
    return folder, name


def libraries(folder):
    """The libraries in a folder (a linker may leave files of its own beside one it makes)."""
    suffix = the_c_side().compiling()[3]
    return sorted(name for name in os.listdir(folder) if name.endswith(suffix))


def keeper(folder, **how):
    return built.OnWindows(folder) if os.name == "nt" else built.Own(folder, os.getuid(), **how)


def copied(built_once, tmp_path):
    """A folder of this test's own with the file built once in it, kept as a keeper leaves it."""
    folder, name = built_once
    mine = tmp_path / "fjotur" / "built"
    keeper(mine).close()
    shutil.copy(folder / name, mine / name)
    if os.name != "nt":
        os.chmod(mine / name, 0o700)
    return mine, name


def test_where_it_is_kept_is_the_users_own_folder_for_what_can_be_made_again():
    home = lambda: pathlib.Path("/srv/someone")  # noqa: E731
    assert built.where("Linux", {}, home) == pathlib.Path("/srv/someone/.cache/fjotur/built")
    elsewhere = pathlib.Path("/kept/elsewhere").absolute()  # (from the root, as this system writes that)
    assert built.where("Linux", {"XDG_CACHE_HOME": str(elsewhere)}, home) == elsewhere / "fjotur" / "built"
    assert built.where("Linux", {"XDG_CACHE_HOME": "not/from/the/root"}, home) == pathlib.Path("/srv/someone/.cache/fjotur/built")
    assert built.where("Linux", {"XDG_CACHE_HOME": ""}, home) == pathlib.Path("/srv/someone/.cache/fjotur/built")
    assert built.where("Darwin", {"XDG_CACHE_HOME": "/kept/elsewhere"}, home) == pathlib.Path("/srv/someone/Library/Caches/fjotur/built")
    assert built.where("Windows", {"LOCALAPPDATA": "/data/local"}, home) == pathlib.Path("/data/local/fjotur/built")
    assert built.where("Windows", {}, home) == pathlib.Path("/srv/someone/AppData/Local/fjotur/built")
    assert built.where("Linux", {"TMPDIR": "/somewhere/shared"}, home) == pathlib.Path("/srv/someone/.cache/fjotur/built")  # (never among temporary files)
    assert "XDG_CACHE_HOME" in built.to_keep_it_elsewhere("Linux") and built.to_keep_it_elsewhere("Darwin") == ""


@posix
@pytest.mark.parametrize("under", [0o022, 0o002, 0o000, 0o077, 0o300])
def test_the_folder_is_made_for_the_user_alone_whatever_the_mask(tmp_path, mask, under):
    (tmp_path / "cache").mkdir()  # (the system's folder is there already, and is not the keeper's to change)
    mask(under)
    folder = tmp_path / "cache" / "fjotur" / "built"
    kept = built.Own(folder, os.getuid())
    kept.close()
    assert mode(folder) == 0o700 and mode(folder.parent) == 0o700
    built.Own(folder, os.getuid()).close()  # and is taken as it is the next time


@posix
@pytest.mark.parametrize("under", [0o000, 0o002, 0o022, 0o300])
def test_the_folders_above_it_that_are_not_there_are_made_for_the_user_alone_too_and_one_that_is_there_is_left(tmp_path, mask, under):
    there = tmp_path / "there already"
    there.mkdir()
    os.chmod(there, 0o755)
    mask(under)
    folder = there / "not there" / "cache" / "fjotur" / "built"
    built.Own(folder, os.getuid()).close()
    assert [mode(each) for each in (folder, folder.parent, folder.parent.parent, folder.parent.parent.parent)] == [0o700] * 4
    assert mode(there) == 0o755  # (not the keeper's to change)


@posix
def test_a_folder_already_there_is_not_changed_and_one_others_may_write_to_is_refused(tmp_path):
    folder = tmp_path / "fjotur" / "built"
    folder.mkdir(parents=True)
    for as_it_is in (0o755, 0o750, 0o700):  # nobody else writes: taken, and left as it is
        os.chmod(folder, as_it_is)
        built.Own(folder, os.getuid()).close()
        assert mode(folder) == as_it_is
    for as_it_is in (0o770, 0o720, 0o702, 0o777, 0o1777):  # a group writes, or everyone: refused, and not made the user's alone unasked
        os.chmod(folder, as_it_is)
        with pytest.raises(built.Refused, match="may be written to by others"):
            built.Own(folder, os.getuid())
        assert mode(folder) == as_it_is
    os.chmod(folder, 0o700)


@posix
def test_a_link_where_the_folder_should_be_is_refused(tmp_path):
    real = tmp_path / "elsewhere"
    real.mkdir(mode=0o700)
    (tmp_path / "fjotur").mkdir()
    os.symlink(real, tmp_path / "fjotur" / "built")
    with pytest.raises(built.Refused, match="is a link"):
        built.Own(tmp_path / "fjotur" / "built", os.getuid())
    (tmp_path / "file").mkdir()
    (tmp_path / "file" / "built").write_bytes(b"")  # and a file there
    with pytest.raises(built.Refused, match="not a folder"):
        built.Own(tmp_path / "file" / "built", os.getuid())


@posix
def test_another_users_folder_is_refused(tmp_path):
    def of_another(what, **how):
        seen = os.stat(what, **how)
        return os.stat_result((*seen[:4], seen.st_uid + 1, *seen[5:]))

    with pytest.raises(built.Refused, match="is another user's"):
        built.Own(tmp_path / "fjotur" / "built", os.getuid(), looked=of_another)
    with pytest.raises(built.Refused, match="is another user's"):  # (the same, asked as the user it is not of)
        built.Own(tmp_path / "fjotur" / "built", os.getuid() + 1)


@posix
def test_a_file_that_is_another_users_or_a_link_or_others_may_write_to_is_not_loaded(built_once, tmp_path):
    folder, name = copied(built_once, tmp_path)

    def file_of_another(what, **how):
        seen = os.stat(what, **how)
        return os.stat_result((*seen[:4], seen.st_uid + 1, *seen[5:])) if what == name else seen

    kept = built.Own(folder, os.getuid(), looked=file_of_another)
    with pytest.raises(built.Refused, match="is another user's"):
        kept.load(name)
    kept.close()
    kept = built.Own(folder, os.getuid())
    try:
        kept.load(name).arithmetic()  # (as a keeper left it, it is loaded)
        for as_it_is in (0o770, 0o702, 0o775):
            os.chmod(folder / name, as_it_is)
            with pytest.raises(built.Refused, match="may be written to by others"):
                kept.load(name)
        os.chmod(folder / name, 0o755)  # others may read and run it, not write: loaded
        kept.load(name).arithmetic()
        os.rename(folder / name, tmp_path / "moved")
        os.symlink(tmp_path / "moved", folder / name)
        with pytest.raises(built.Refused, match="is a link"):
            kept.load(name)
        os.unlink(folder / name)
        os.mkdir(folder / name)
        with pytest.raises(built.Refused, match="is not a file"):
            kept.load(name)
        os.rmdir(folder / name)
        with pytest.raises(built.Refused):
            kept.load(name)  # none there
    finally:
        kept.close()


@posix
@pytest.mark.parametrize("under", [0o002, 0o022])
def test_what_is_built_is_kept_for_the_user_alone_whatever_the_mask_and_loaded(built_once, tmp_path, mask, under):
    """A mask that lets a group write (the default on some systems) leaves what a compiler makes writable by the
    group: the keeper says the file's mode itself, and does not then refuse what it has just taken."""
    kept_at, name = built_once
    mask(under)
    folder = tmp_path / "fjotur" / "built"
    kept = built.Own(folder, os.getuid())
    try:
        made = kept.being_made(name)
        assert made.parent == folder and made.name != name and str(os.getpid()) in made.name and made.suffix == pathlib.Path(name).suffix
        with open(kept_at / name, "rb") as source, open(made, "wb") as into:  # (made as a compiler would: under the mask)
            into.write(source.read())
        os.chmod(made, 0o777 & ~under)
        kept.take(made, name)
        assert mode(folder / name) == 0o700 and libraries(folder) == [name]
        kept.load(name).arithmetic()
    finally:
        kept.close()


@posix
def test_what_was_built_is_taken_only_as_a_file_of_the_users_in_the_folder(built_once, tmp_path):
    kept_at, name = built_once
    folder = tmp_path / "fjotur" / "built"
    kept = built.Own(folder, os.getuid())
    try:
        made = kept.being_made(name)
        os.symlink(kept_at / name, made)  # a link where the compiler was to write
        with pytest.raises(built.Refused, match="is a link"):
            kept.take(made, name)
        os.unlink(made)
        os.mkdir(made)
        with pytest.raises(built.Refused, match="is not a file"):
            kept.take(made, name)
        os.rmdir(made)
        with pytest.raises(built.Refused, match="not in the folder"):
            kept.take(made, name)  # nothing was made there
        assert not kept.has(name)
        shutil.copy(kept_at / name, made)
        kept.close()

        def file_of_another(what, **how):  # (the folder is the user's; a file in it is not)
            seen = os.stat(what, **how)
            return os.stat_result((*seen[:4], seen.st_uid + stat.S_ISREG(seen.st_mode), *seen[5:]))

        kept = built.Own(folder, os.getuid(), looked=file_of_another)
        with pytest.raises(built.Refused, match="is another user's"):
            kept.take(made, name)
        assert not kept.has(name)
    finally:
        kept.close()


def test_the_c_side_is_built_once_into_the_folder_and_loaded_from_there_after(built_once, tmp_path, monkeypatch):
    folder, name = copied(built_once, tmp_path)
    run = subprocess.run

    def not_compiling(command, **how):  # (which compiler there is may be asked; nothing is built)
        return pytest.fail("built again, where it was kept") if "-shared" in command else run(command, **how)

    monkeypatch.setattr(subprocess, "run", not_compiling)
    lib = the_c_side().build(keeping=lambda: keeper(folder))
    assert lib.arithmetic() >= 2 and libraries(folder) == [name]


def test_a_build_that_fails_leaves_nothing_in_the_folder(tmp_path, monkeypatch):
    folder = tmp_path / "fjotur" / "built"

    run = subprocess.run

    def fails(command, **how):
        if "-shared" not in command:
            return run(command, **how)
        pathlib.Path(command[command.index("-o") + 1]).write_bytes(b"half of one")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fails)
    with pytest.raises(subprocess.CalledProcessError):
        the_c_side().build(keeping=lambda: keeper(folder))
    assert os.listdir(folder) == []


def test_two_forms_of_the_c_side_are_two_libraries_under_two_names(built_once):
    folder, name = built_once
    as_it_is = the_c_side().build(keeping=lambda: keeper(folder))
    plain = the_c_side().build(plain=True, keeping=lambda: keeper(folder))
    again = the_c_side().build(keeping=lambda: keeper(folder))
    assert len(libraries(folder)) == 2 and name in libraries(folder)
    assert plain._handle != as_it_is._handle and again._handle == as_it_is._handle
    assert plain.matrix_unit_bits() == 0  # (the form without vector instructions says it has no matrix unit, whatever the processor)


def test_a_file_where_temporary_files_are_kept_is_never_loaded(built_once, tmp_path, monkeypatch):
    """Whatever lies among the temporary files under the name the C side would have there, it is not looked for:
    the C side is built into its own folder and loaded from there."""
    folder = tmp_path / "fjotur" / "built"
    shared = tmp_path / "temporary"
    shared.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(shared))
    source = pathlib.Path(the_c_side().__file__).with_suffix(".c")
    compiler, for_this_processor, system, suffix = the_c_side().compiling()
    said = hashlib.sha256(source.read_bytes() + the_c_side().ROUNDING.read_bytes() + " ".join(compiler + for_this_processor + system).encode()).hexdigest()[:16]
    assert built_once[1] == f"integer_forward_{said}{suffix}"  # (the name is of this form of it)
    there = [shared / f"integer_forward_{getattr(os, 'getuid', lambda: 0)()}_{said}{suffix}", shared / built_once[1]]
    for file in there:
        file.write_bytes(b"not the C side")
    assert the_c_side().build(keeping=lambda: keeper(folder)).arithmetic() >= 2
    assert libraries(folder) == [built_once[1]] and all(file.read_bytes() == b"not the C side" for file in there)


def test_where_a_folder_cannot_be_asked_whose_it_is_links_are_still_refused(built_once, tmp_path):
    folder, name = built_once
    mine = tmp_path / "fjotur" / "built"
    kept = built.OnWindows(mine)
    assert not kept.has(name)
    made = kept.being_made(name)
    shutil.copy(folder / name, made)
    kept.take(made, name)
    assert kept.has(name) and libraries(mine) == [name]
    kept.load(name).arithmetic()
    kept.discard(made)  # (gone already: nothing happens)
    if os.name != "nt":  # (making a link takes a right of its own there)
        os.rename(mine / name, tmp_path / "moved")
        os.symlink(tmp_path / "moved", mine / name)
        with pytest.raises(built.Refused, match="is a link"):
            kept.load(name)
        os.symlink(tmp_path, tmp_path / "linked")
        with pytest.raises(built.Refused, match="is a link"):
            built.OnWindows(tmp_path / "linked")
    kept.close()


def test_the_keeper_is_this_systems_and_on_the_users_folder(tmp_path):
    kept = built.own(environ={"XDG_CACHE_HOME": str(tmp_path / "x"), "LOCALAPPDATA": str(tmp_path / "x")}, home=lambda: tmp_path / "home")
    try:
        assert isinstance(kept, built.OnWindows if os.name == "nt" else built.Own)
        assert kept.folder == built.where(environ={"XDG_CACHE_HOME": str(tmp_path / "x"), "LOCALAPPDATA": str(tmp_path / "x")}, home=lambda: tmp_path / "home") and kept.folder.is_dir()
    finally:
        kept.close()
