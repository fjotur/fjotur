"""What a host keeps can be read by its owner's account and by no other of the machine."""

import os
import pathlib
import stat
import sys

import pytest
from test_job_units import drive, job, pool  # noqa: F401 - the job service and a unit of another machine's

from fjotur.job.store import Desk, Folder
from fjotur.models import catalog
from fjotur.new_pool import make_pool
from fjotur.only_the_owners import close_to_others, for_compiled, for_temporary, keep_private, opened, own_folders, own_temporary
from fjotur.request_log import RequestLog

JOB = job("x", ["/usr/bin/true"], resources={"threads": 1, "memory_gib": 1, "max_minutes": 1})
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps a user's folder from the others by itself")
rights = lambda path: stat.S_IMODE(os.stat(path).st_mode)  # noqa: E731


def for_others(folder: pathlib.Path) -> list[str]:
    """What another account of this machine could read of ``folder``, were it let in to where the folder is."""
    found, line = [], [folder]
    while line:
        path = line.pop()
        mode = rights(path)
        if path.is_dir():
            if mode & 0o011:  # may be gone into
                line += path.iterdir()
            if mode & 0o044:
                found.append(f"{path.relative_to(folder)}/")
        elif mode & 0o044:
            found.append(str(path.relative_to(folder)))
    return sorted(found)


@pytest.fixture(autouse=True)
def as_most_accounts_are():
    before = os.umask(0o022)
    yield
    os.umask(before)


def a_pool(folder):
    settings = folder / "host.toml"
    [(name, model)] = list(catalog.shipped().items())[:1]
    make_pool(settings, machine="mini", model=model, address="192.0.2.7", network="home network")
    (folder / "status.json").write_text("{}")
    Desk(Folder(folder / "jobs")).submit("owner", JOB)
    return settings


def test_nothing_of_a_new_hosts_folder_can_be_read_by_another_account(tmp_path):
    own, said = tmp_path / "fjotur", []
    own.mkdir()
    settings = a_pool(own)
    assert "status.json" in for_others(own)  # as it was: this test sees what it is to see
    keep_private(settings, own, said.append)
    assert rights(own) == 0o700 and for_others(own) == []
    (own / "made-later.json").write_text("{}")
    assert for_others(own) == []  # whatever is written there later, by whichever program
    assert len(said) == 1 and str(own) in said[0]
    keep_private(settings, own, said.append)
    assert len(said) == 1  # said once, when something was changed


def test_a_folder_from_before_is_closed_at_the_next_start(tmp_path):
    own = tmp_path / "fjotur"
    (own / "jobs").mkdir(parents=True)
    os.chmod(own, 0o755)
    (own / "host.log").write_text("a line")
    keep_private(own / "host.toml", own, lambda line: None)
    assert (rights(own), rights(own / "jobs"), rights(own / "host.log")) == (0o700, 0o700, 0o600)


def test_a_folder_somebody_named_for_the_settings_is_not_closed_but_the_hosts_own_in_it_are(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    settings = a_pool(home)
    (home / "a-letter.txt").write_text("not Fjotur's")
    keep_private(settings, tmp_path / "home" / ".config" / "fjotur", lambda line: None)
    assert rights(home) == 0o755 and rights(home / "a-letter.txt") == 0o644
    assert rights(home / "jobs") == 0o700 and not [p for p in for_others(home) if p.startswith(("jobs", "secrets", "asks"))]


def test_a_link_and_what_it_leads_to_are_left_as_they_are(tmp_path):
    elsewhere, own, said = tmp_path / "elsewhere", tmp_path / "fjotur", []
    elsewhere.mkdir()
    own.symlink_to(elsewhere)
    keep_private(own / "host.toml", own, said.append)
    assert rights(elsewhere) == 0o755 and len(said) == 1 and "is a link" in said[0]


def test_nothing_more_is_allowed_than_was_and_another_accounts_is_left(tmp_path, monkeypatch):
    narrow, said = tmp_path / "narrow", []
    narrow.mkdir(mode=0o700)
    os.chmod(narrow, 0o500)
    assert close_to_others(narrow, said.append) is False and rights(narrow) == 0o500
    os.chmod(narrow, 0o555)
    assert close_to_others(narrow, said.append) is True and rights(narrow) == 0o500
    os.chmod(narrow, 0o755)
    monkeypatch.setattr(os, "getuid", lambda: 12345)
    assert close_to_others(narrow, said.append) is False and rights(narrow) == 0o755 and "another account's" in said[0]
    assert close_to_others(tmp_path / "none", said.append) is False and len(said) == 1
    assert close_to_others(narrow, said.append, "win32") is False


def test_a_job_and_its_log_are_written_for_their_owner_alone(tmp_path):
    with open(tmp_path / "log.txt", "a", opener=opened) as f:
        f.write("x")
    assert rights(tmp_path / "log.txt") == 0o600
    folder = Folder(tmp_path / "jobs")
    Desk(folder).submit("owner", JOB)
    files = [p for p in (tmp_path / "jobs").rglob("*") if p.is_file()]
    assert files and all(rights(p) == 0o600 for p in files)


def test_the_job_services_folders_are_closed_before_a_job_is_in_them_wherever_they_are(tmp_path):
    named, said = tmp_path / "shared" / "work-of-mine", []
    named.mkdir(parents=True)
    (named / "a-letter.txt").write_text("not Fjotur's")
    (named / "jobs").mkdir()  # from before
    Folder(named).close(said.append)
    assert {name: rights(named / name) for name in ("requests", "jobs", "blobs", "runs")} == dict.fromkeys(("requests", "jobs", "blobs", "runs"), 0o700)
    assert rights(named) == 0o755 and rights(named / "a-letter.txt") == 0o644 and said == []
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "linked").mkdir()
    (tmp_path / "linked" / "jobs").symlink_to(elsewhere)
    own_folders(tmp_path / "linked", ("jobs",), said.append)
    assert rights(elsewhere) == 0o755 and "is a link" in said[0]


def test_a_job_that_ran_here_or_on_another_machine_left_nothing_for_others(pool):  # noqa: F811
    """What it printed and what it made too, which the command writes with rights of its own choosing."""
    folder, desk, runner, program, units, tmp, lines = pool
    folder.close(lines.append)
    assert (rights(tmp / "pc" / "work"), rights(tmp / "pc" / "given")) == (0o700, 0o700)  # there before a job came
    for key, requires in (("here", {}), ("far", {"requires": {"platform": "linux-x86_64"}})):
        desk.submit("owner", job(key, ["/bin/sh", "-c", "echo said; echo made > {out:made}"], outputs={"made": {"max_bytes": 100, "return": True}}, **requires))
        assert drive(runner, folder, "owner", key)["state"] == "done", lines
        where = folder.job("owner", key)
        assert rights(where / "log.txt") == 0o600 and rights(where / "state.json") == 0o600
        assert (where / "out" / "made").read_text() == "made\n"
        assert (rights(tmp / "pc" / "work"), rights(tmp / "pc" / "given")) == (0o700, 0o700)  # each job's own is made inside these
    left = for_others(folder.root)
    assert not [path for path in left if path.startswith(("jobs", "requests", "blobs", "runs"))], left


def test_the_requests_log_and_the_hosts_own_are_made_for_their_owner_alone(tmp_path, monkeypatch):
    from fjotur.host.__main__ import main

    RequestLog(tmp_path / "requests", lambda: 1_000_000.0, ["m"], print).refused(via="openai", why="busy", model="m")
    [day] = (tmp_path / "requests").glob("*.jsonl")
    assert rights(day) == 0o600
    monkeypatch.setattr(sys, "stdout", sys.stdout)  # (the command puts the log in their place: put back after)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    (tmp_path / "host.toml").write_text('machine = "mini"\njoin = "127.0.0.1:1"\nweights = ["m"]\n')
    main(["pause", "--settings", str(tmp_path / "host.toml"), "--log", str(tmp_path / "host.log")])
    sys.stdout.flush()
    assert "PAUSED" in (tmp_path / "host.log").read_text() and rights(tmp_path / "host.log") == 0o600


def test_a_host_closes_its_folder_before_it_does_anything_else(tmp_path, monkeypatch):
    """Through the host's own command, up to where it looks for an invite to trade: closed by then."""
    from fjotur import joining
    from fjotur.host.__main__ import main

    own, seen = tmp_path / "fjotur", []
    (own / "jobs").mkdir(parents=True)

    class Enough(Exception):
        pass

    def look(settings, *given, **more):
        seen.append((rights(settings.parent), rights(settings.parent / "jobs")))
        raise Enough

    monkeypatch.setattr("fjotur.app.settings_folder", lambda *given: own)
    monkeypatch.setattr(joining, "until_joined", look)
    with pytest.raises(Enough):
        main(["run", "--settings", str(own / "host.toml")])
    assert seen == [(0o700, 0o700)]


def test_what_computes_has_its_temporary_files_in_a_folder_of_this_account_alone_empty_at_every_start(tmp_path):
    root, said = tmp_path / "settings", []
    root.mkdir(mode=0o700)
    given = for_temporary(root, said.append)
    folder = root / "temporary"
    assert given == {"TMPDIR": str(folder)} and rights(folder) == 0o700 and not said
    (folder / "comgr-1").mkdir()
    (folder / "comgr-1" / "a.so").write_text("left by the start before")
    os.chmod(folder, 0o777)
    assert for_temporary(root, said.append) == given and list(folder.iterdir()) == [] and rights(folder) == 0o700 and not said


def test_a_temporary_folder_that_is_a_link_or_where_others_write_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "systems"))
    (tmp_path / "systems").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "kept").write_text("somebody's")

    def another(root, said):
        used = pathlib.Path(for_temporary(root, said.append)["TMPDIR"])
        assert used.parent == tmp_path / "systems" and rights(used) == 0o700 and not list(used.iterdir()) and len(said) == 1 and str(used) in said[0]
        return used

    root = tmp_path / "settings"
    root.mkdir(mode=0o700)
    (root / "temporary").symlink_to(elsewhere)
    first = another(root, [])
    assert (elsewhere / "kept").read_text() == "somebody's" and (root / "temporary").is_symlink()  # neither gone through nor taken away
    assert another(root, []) != first
    (root / "temporary").unlink()
    (root / "temporary").write_text("a file")
    another(root, [])
    (root / "temporary").unlink()
    os.chmod(root, 0o777)  # whoever may write there could put another folder in its place
    another(root, [])
    os.chmod(root, 0o755)  # (they may look, and no more)
    assert for_temporary(root, print) == {"TMPDIR": str(root / "temporary")}
    monkeypatch.setattr(os, "getuid", lambda: os.stat(tmp_path).st_uid + 1)  # as though all there were another account's
    another(root, [])


def test_only_what_computes_is_given_it(tmp_path):
    from fjotur.host.__main__ import spawner, take_stock

    spawn = spawner({**os.environ, "TMPDIR": "/of/the/system"}, {"TMPDIR": str(tmp_path)})
    for module, wanted in (("fjotur.serve", str(tmp_path)), ("fjotur.job", "/of/the/system"), ("fjotur.front", str(tmp_path))):
        started = spawn([sys.executable, "-c", "import os; print(os.environ['TMPDIR'])", "-m", module])
        assert started.communicate(timeout=60)[0].strip() == wanted
    made = tmp_path / "made"
    spawn([sys.executable, "-c", f"import os; os.mkdir({str(made)!r}, 0o770)", "-m", "fjotur.serve"]).communicate(timeout=60)
    assert rights(made) == 0o700  # (as AMD's compiler makes its own)
    asked = []

    def run(words, **more):
        asked.append(more["env"]["TMPDIR"])
        raise OSError("not here")

    with pytest.raises((SystemExit, OSError)):
        take_stock(False, run=run, computing={"TMPDIR": str(tmp_path)}, say=lambda line: None)
    assert asked == [str(tmp_path)]


def test_windows_is_told_by_the_names_it_has(tmp_path):
    assert for_temporary(tmp_path, print, system="win32") == {"TEMP": str(tmp_path / "temporary"), "TMP": str(tmp_path / "temporary")}


def test_a_temporary_folder_beside_the_systems_others_goes_when_the_host_ends(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    root, ends = tmp_path / "settings", []
    root.mkdir()
    os.chmod(root, 0o777)
    used = pathlib.Path(for_temporary(root, lambda line: None, at_the_end=ends.append)["TMPDIR"])
    (used / "comgr-1").mkdir()
    ends.pop()()
    assert not used.exists() and not ends
    os.chmod(root, 0o700)
    for_temporary(root, print, at_the_end=ends.append)
    assert not ends  # (the one in its own folder is emptied at the next start)


def test_a_process_whose_temporary_folder_others_share_is_given_one_of_its_own(tmp_path, monkeypatch):
    shared, own = tmp_path / "shared", tmp_path / "own"
    shared.mkdir()
    os.chmod(shared, 0o1777)  # (as a Linux machine's /tmp is)
    own.mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(own)
    (shared / "mine").mkdir(mode=0o700)
    monkeypatch.setattr("tempfile.tempdir", None)
    monkeypatch.delenv("TMPDIR", raising=False)

    def after(given):
        environ, ends = {} if given is None else {"TMPDIR": str(given)}, []
        monkeypatch.setattr("tempfile.tempdir", str(shared))
        own_temporary(environ, ends.append)
        return environ.get("TMPDIR"), ends

    names = set()
    for given in (None, "", shared, tmp_path / "link", tmp_path / "not-there", "own"):
        used, ends = after(given)
        folder = pathlib.Path(used)
        assert folder.parent == shared and rights(folder) == 0o700 and not list(folder.iterdir()), given
        names.add(used)
        (folder / "a.so").write_text("made")
        ends.pop()()
        assert not folder.exists() and not ends
    assert len(names) == 6  # (a new name each time)
    for given in (own, shared / "mine"):  # as a host gives it, and as the system does
        assert after(given) == (str(given), [])
    os.chmod(own, 0o750)
    assert after(own)[0] != str(own)
    os.chmod(own, 0o700)


def test_where_no_temporary_folder_of_this_account_alone_can_be_made_none_is_used(tmp_path, monkeypatch):
    shared, own = tmp_path / "shared", tmp_path / "own"
    shared.mkdir()
    own.mkdir(mode=0o700)
    (shared / "mine").mkdir(mode=0o700)
    os.chmod(shared, 0o777)  # whoever may write there, with nothing against it, could put another in its place

    def refused(given, why):
        monkeypatch.setattr("tempfile.tempdir", str(shared))
        environ, there = {"TMPDIR": str(given)}, sorted(shared.iterdir())
        with pytest.raises(OSError, match=why):
            own_temporary(environ, pytest.fail)
        assert environ == {"TMPDIR": str(given)} and sorted(shared.iterdir()) == there  # nothing is left, and nothing said to be used

    refused(shared, "other accounts can change")
    refused(shared / "mine", "other accounts can change")
    real = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real + 1)  # as though it were another account's
    refused(own, "other accounts can change")


def test_windows_has_a_temporary_folder_for_each_account(tmp_path):
    environ = {}
    own_temporary(environ, pytest.fail, system="win32")
    assert environ == {}


def test_the_kernels_amds_compiler_keeps_are_in_a_folder_of_this_account_alone_or_are_not_kept(tmp_path):
    root, said = tmp_path / "settings", []
    root.mkdir(mode=0o700)
    given = for_compiled(root, said.append)
    folder = root / "compiled"
    assert given == {"AMD_COMGR_CACHE": "1", "AMD_COMGR_CACHE_DIR": str(folder)} and rights(folder) == 0o700
    (folder / "llvmcache-1").write_text("a kernel")
    keep_private(root / "host.toml", root, said.append)
    assert for_compiled(root, said.append) == given and (folder / "llvmcache-1").exists() and rights(folder) == 0o700 and not said  # kept from start to start
    for open_to in (0o755, 0o711, 0o770):  # what a group may write in there others could have come to, whatever the folder lets them do itself
        (folder / "llvmcache-1").write_text("a kernel")
        os.chmod(folder / "llvmcache-1", 0o664)
        os.chmod(folder, open_to)
        del said[:]
        keep_private(root / "host.toml", root, lambda line: None)  # (a host's start closes its folders first: this one it leaves to be found as it was)
        assert for_compiled(root, said.append) == given and list(folder.iterdir()) == [] and rights(folder) == 0o700 and len(said) == 1
    folder.rmdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "llvmcache-1").write_text("somebody's")
    folder.symlink_to(elsewhere)
    assert for_compiled(root, said.append) == {"AMD_COMGR_CACHE": "0"} and (elsewhere / "llvmcache-1").exists() and folder.is_symlink()
    folder.unlink()
    os.chmod(root, 0o777)
    assert for_compiled(root, said.append) == {"AMD_COMGR_CACHE": "0"} and not folder.exists()
