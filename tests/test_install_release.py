import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from fjotur import install_release, release_manifest, signed

SSH_KEYGEN = shutil.which("ssh-keygen")
signing = pytest.mark.skipif(SSH_KEYGEN is None, reason="needs OpenSSH's ssh-keygen to sign")
PACKAGE = pathlib.Path(install_release.__file__).parent
WHEEL = "fjotur-1.5.0-py3-none-any.whl"
LISTS = {install_release.pylock(b): f"# the packages for {b}\n".encode() for b in ("none", "cu126", "cu132")}
SMI = "| NVIDIA-SMI 582.99   Driver Version: 582.99   CUDA Version: {} |"


@pytest.mark.parametrize("said,chosen", [(None, "none"), (SMI.format("13.2"), "cu132"), (SMI.format("13.4"), "cu132"),
                                         (SMI.format("13.0"), "cu126"), (SMI.format("12.6"), "cu126"),
                                         ("| NVIDIA-SMI 617.42   KMD Version: 617.42   CUDA UMD Version: 13.4 |", "cu132")])
def test_the_list_is_the_one_the_cards_driver_runs(said, chosen):
    assert install_release.backend(said) == chosen


def test_a_driver_too_old_or_unread_stops_rather_than_guessing():
    with pytest.raises(install_release.NotHere, match="update the card's driver"):
        install_release.backend(SMI.format("12.4"))
    with pytest.raises(install_release.NotHere, match="does not say"):
        install_release.backend("NVIDIA-SMI has failed")


@pytest.fixture
def owner(tmp_path):
    subprocess.run([SSH_KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "owner", "-f", str(tmp_path / "owner")], check=True)

    def release(version, files, folder, now=None, days=90):
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (folder / name).write_bytes(data)
        (folder / "manifest.json").write_bytes(release_manifest.write(version, files, now=now, days=days))
        (folder / "manifest.json.sig").unlink(missing_ok=True)
        subprocess.run([SSH_KEYGEN, "-q", "-Y", "sign", "-f", str(tmp_path / "owner"), "-n", "fjotur-release",
                        str(folder / "manifest.json")], check=True, capture_output=True)
        return folder

    return release, (tmp_path / "owner.pub").read_text().strip()


class Uv:
    """uv as the install uses it: an environment appears with its command; everything asked is kept."""

    def __init__(self, fail=None):
        self.asked, self.fail = [], fail

    def __call__(self, words):
        self.asked.append([str(w) for w in words])
        if self.fail and self.fail in words:
            raise subprocess.CalledProcessError(1, words)
        if words[1:2] == ["venv"]:
            env = pathlib.Path(words[-1])
            (env / "bin").mkdir(parents=True)
            (env / "bin" / "fjotur").write_text("#!/bin/sh\n")


def installing(tmp_path, owner, files=None, card=None, tools_said="", **more):
    release, key = owner
    folder = release("1.5.0", files or {WHEEL: b"the wheel", **LISTS}, tmp_path / "download")
    uv = Uv(**more)
    places = dict(envs=tmp_path / "data" / "envs", bin=tmp_path / "bin", settings=tmp_path / "settings")
    argv = ["install", "--files", str(folder), "--seen", str(places["settings"] / "release-seen.json"), "--uv", "uv",
            "--bin", str(places["bin"]), "--envs", str(places["envs"]), "--settings-folder", str(places["settings"])]

    def go():
        install_release.main(argv, trusted=[key], run=uv, said_by_card=lambda: card, windows=False, listed=lambda _: tools_said,
                             which=lambda name: None)

    return go, uv, places, folder


@signing
def test_a_release_is_installed_from_its_list_and_its_wheel_by_their_hashes(tmp_path, owner):
    go, uv, places, folder = installing(tmp_path, owner, card=SMI.format("13.2"))
    go()
    env = (places["envs"] / "1.5.0-cu132-1").resolve()
    assert [a[1:3] for a in uv.asked] == [["venv", "--quiet"], ["pip", "install"], ["pip", "install"]]
    assert uv.asked[1][-1] == str(folder / "pylock.cu132.toml") and "--no-build" in uv.asked[1]
    assert "--require-hashes" in uv.asked[2] and "--no-deps" in uv.asked[2]
    assert "--hash=sha256:" in (folder / "fjotur.txt").read_text()
    command = places["bin"] / "fjotur"
    assert command.is_symlink() and pathlib.Path(os.readlink(command)) == env / "bin" / "fjotur"
    assert release_manifest.Seen(places["settings"] / "release-seen.json").newest("stable")[0] == "1.5.0"


@signing
def test_a_list_that_is_not_the_one_signed_installs_nothing(tmp_path, owner):
    go, uv, places, folder = installing(tmp_path, owner)
    (folder / "pylock.none.toml").write_text("numpy @ https://elsewhere/numpy.whl\n")
    with pytest.raises(SystemExit, match="not the file release 1.5.0 signed"):
        go()
    assert uv.asked == [] and not (places["bin"] / "fjotur").exists()


@signing
def test_another_program_called_fjotur_is_left_as_it_is(tmp_path, owner):
    go, uv, places, _ = installing(tmp_path, owner)
    places["bin"].mkdir()
    (places["bin"] / "fjotur").write_text("someone else's\n")
    with pytest.raises(SystemExit, match="another program called fjotur"):
        go()
    assert uv.asked == [] and (places["bin"] / "fjotur").read_text() == "someone else's\n"


@signing
def test_the_earlier_way_is_replaced_and_a_kept_host_moves_to_the_new_one(tmp_path, owner):
    go, uv, places, _ = installing(tmp_path, owner, tools_said="fjotur v1.4.0\n- fjotur\n")
    places["bin"].mkdir()
    (places["bin"] / "fjotur").symlink_to(tmp_path / "share" / "uv" / "tools" / "fjotur" / "bin" / "fjotur")
    places["settings"].mkdir()
    (places["settings"] / "settings-path").write_text(str(tmp_path / "here" / "host.toml"))
    (tmp_path / "here").mkdir()
    asked = uv.__class__.__call__

    class WithAHost(Uv):  # the new version's `fjotur install` starts its host, which says it is up
        def __call__(self, words):
            asked(self, words)
            if words[1:] == ["install"]:
                env = pathlib.Path(words[0]).parent.parent.name
                (tmp_path / "here" / install_release.STARTED).write_text(f'{{"env": "{env}", "turning_s": 11}}')

    uv.__class__ = WithAHost
    go()
    env = (places["envs"] / "1.5.0-none-1").resolve()
    assert ["uv", "tool", "uninstall", "fjotur"] in uv.asked
    assert uv.asked[-1] == [str(env / "bin" / "fjotur"), "install"]
    assert pathlib.Path(os.readlink(places["bin"] / "fjotur")) == env / "bin" / "fjotur"


@signing
def test_installed_again_it_goes_beside_and_only_the_one_before_is_kept(tmp_path, owner):
    go, uv, places, _ = installing(tmp_path, owner)
    for _ in range(3):
        go()
    assert sorted(p.name for p in places["envs"].iterdir() if p.is_dir()) == ["1.5.0-none-2", "1.5.0-none-3"]


@signing
def test_what_uv_could_not_install_leaves_no_half_environment(tmp_path, owner):
    go, uv, places, _ = installing(tmp_path, owner, fail="--require-hashes")
    with pytest.raises(SystemExit, match="uv could not install it"):
        go()
    assert not any(p.is_dir() for p in places["envs"].iterdir()) and not (places["bin"] / "fjotur").exists()


@signing
def test_the_packed_code_checks_on_its_own(tmp_path, owner):
    """The zip an installer carries runs with nothing of this checkout on the path, and trusts only the keys written in
    it (none, as committed: nothing passes until the owner's keys are)."""
    release, _ = owner
    folder = release("1.5.0", {WHEEL: b"the wheel", **LISTS}, tmp_path / "download")
    (tmp_path / "check.pyz").write_bytes(install_release.pack(PACKAGE))
    refused = subprocess.run([sys.executable, "-I", str(tmp_path / "check.pyz"), "check", "--files", str(folder),
                              "--seen", str(tmp_path / "seen.json")], capture_output=True, text=True, cwd=tmp_path)
    assert refused.returncode != 0 and "not trusted" in refused.stderr


def test_the_packed_code_names_an_amd_card_with_nothing_else_of_the_package_there(tmp_path):
    """On a Linux machine with such a card and no NVIDIA one, the installer asks for its name before anything is installed."""
    device = tmp_path / "drm" / "card0" / "device"
    device.mkdir(parents=True)
    for leaf, said in (("vendor", "0x1002"), ("device", "0x7590"), ("revision", "0xc0")):
        (device / leaf).write_text(said + "\n")
    (tmp_path / "amdgpu.ids").write_text("7590,\tC0,\tAMD Radeon RX 9060 XT\n")
    (tmp_path / "check.pyz").write_bytes(install_release.pack(PACKAGE))
    asked = ("import pathlib, sys\nsys.path.insert(0, 'check.pyz')\nfrom fjotur import amd_names, install_release\n"
             "amd_names.AMD_IDS = ('amdgpu.ids',)\nprint(install_release.graphics_unused('linux', lambda words: '', pathlib.Path('drm')))")
    done = subprocess.run([sys.executable, "-I", "-c", asked], capture_output=True, text=True, cwd=tmp_path)
    assert done.stdout.strip() == "['AMD Radeon RX 9060 XT']", done.stderr


def test_the_packed_code_asks_for_no_module_that_is_not_packed_with_it():
    """Wherever in it the import stands: one inside a function is met only on a machine that comes that way."""
    import ast

    packed, missing = {name.removesuffix(".py") for name in install_release.FILES}, []
    for name in install_release.FILES:
        for node in ast.walk(ast.parse((PACKAGE / name).read_text(encoding="utf-8"))):
            asked = []
            if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").split(".")[0] == "fjotur"):
                within = [part for part in (node.module or "").split(".") if part and (node.level or part != "fjotur")]
                asked = [".".join(within)] if within else [alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                asked = [alias.name.removeprefix("fjotur.") for alias in node.names if alias.name.startswith("fjotur.")]
            missing += [f"{name}:{node.lineno} {module}" for module in asked if module not in packed]
    assert missing == []


@signing
def test_an_expired_signature_installs_nothing_and_says_why(tmp_path, owner):
    release, key = owner
    folder = release("1.5.0", {WHEEL: b"the wheel", **LISTS}, tmp_path / "download", now=1_000_000_000)
    with pytest.raises(SystemExit, match="expired"):
        install_release.main(["check", "--files", str(folder), "--seen", str(tmp_path / "seen.json")], trusted=[key])


def test_the_packed_code_is_the_same_bytes_each_time_it_is_made():
    assert install_release.pack(PACKAGE) == install_release.pack(PACKAGE)


def windows_places(tmp_path):
    places = install_release.Places(tmp_path / "envs", tmp_path / "bin", tmp_path / "settings", windows=True)
    for version in ("1.0", "1.1"):
        (tmp_path / "envs" / version / "Scripts").mkdir(parents=True)
        (tmp_path / "envs" / version / "Scripts" / "fjotur.exe").write_text(version)
    return places


def test_on_windows_the_command_doing_the_upgrade_is_changed_once_it_has_ended(tmp_path, monkeypatch):
    places, later = windows_places(tmp_path), []
    assert install_release.link(places, places.envs / "1.0", later.append) is True and later == []
    real = pathlib.Path.replace

    def in_use(self, target):
        if self == places.command():
            raise PermissionError(13, "The process cannot access the file because it is being used by another process", str(self), 32)
        return real(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", in_use)
    assert install_release.link(places, places.envs / "1.1", later.append) is False
    assert places.command().read_text() == "1.0" and places.current() == str(places.envs / "1.1")  # what runs is the new one already
    [[python, *words]] = later
    assert python == str(places.envs / "1.1" / "Scripts" / "python.exe")
    subprocess.run([sys.executable, *words], check=True, timeout=60)  # what is left running, once the command has ended
    assert [(p.name, p.read_text()) for p in places.bin.iterdir()] == [("fjotur.exe", "1.1")]


def swapping(places, version, before="", **more):
    """What ``link`` leaves running, with ``before`` put in front of it (what it meets), up to its end."""
    code = "import os, shutil, sys, time\ntime.sleep = lambda seconds: None\nreal, tries = os.replace, []\n" + before + "\n" + install_release.SWAP
    env = places.envs / version
    return subprocess.run([sys.executable, "-I", "-c", code, str(places.in_env(env)), str(places.command()), str(places.envs / "command"), str(env)],
                          timeout=60, capture_output=True, text=True, **more)


def there(places):
    return {p.name: p.read_text() for p in places.bin.iterdir()}


@pytest.fixture
def upgraded(tmp_path):
    """1.1 is the one that runs; the command is still 1.0's, which was doing the upgrade."""
    places = windows_places(tmp_path)
    install_release.link(places, places.envs / "1.0")
    (places.envs / "command").write_text(str(places.envs / "1.1"))
    return places


def test_what_is_left_running_waits_for_the_command_to_end(upgraded):
    in_use = "def replace(a, b):\n    tries.append(a)\n    if a.endswith('fjotur.exe') and len(tries) < 4: raise PermissionError(13, 'in use')\n    real(a, b)\nos.replace = replace"
    assert swapping(upgraded, "1.1", in_use).returncode == 0 and there(upgraded) == {"fjotur.exe": "1.1"}


def test_it_changes_nothing_once_another_version_runs_or_fjotur_was_removed(upgraded):
    (upgraded.envs / "command").write_text(str(upgraded.envs / "1.2"))  # upgraded again meanwhile: the later one sees to it
    swapping(upgraded, "1.1")
    assert there(upgraded) == {"fjotur.exe": "1.0"}
    (upgraded.envs / "command").unlink()
    upgraded.command().unlink()
    swapping(upgraded, "1.1")
    assert there(upgraded) == {}


@pytest.mark.parametrize("met", ["def copy2(a, b): raise OSError(28, 'no space left')\nshutil.copy2 = copy2",
                                 "def replace(a, b):\n    if a.endswith('.new'): raise PermissionError(13, 'not allowed')\n    real(a, b)\nos.replace = replace"])
def test_a_new_command_that_cannot_be_put_there_leaves_the_old_one_working(upgraded, met):
    swapping(upgraded, "1.1", met)
    assert there(upgraded) == {"fjotur.exe": "1.0"}


@pytest.fixture
def moving(tmp_path):
    """1.0 runs, its host kept; 1.1 has been installed beside it. ``go`` switches to it, ``up``: whether its host comes."""
    places = install_release.Places(tmp_path / "envs", tmp_path / "bin", tmp_path / "settings", windows=False)
    for version in ("1.0", "1.1"):
        (places.envs / version / "bin").mkdir(parents=True)
        (places.envs / version / "bin" / "fjotur").write_text(version)
    places.settings.mkdir()
    (places.settings / "settings-path").write_text(str(places.settings / "host.toml"))
    install_release.link(places, places.envs / "1.0")
    ran = []

    def go(up=True, broken={}):
        def run(words):
            version = pathlib.Path(words[0]).parent.parent.name
            ran.append((version, words[1]))
            if (version, words[1]) in broken:
                raise broken[version, words[1]]
        install_release.switch(places, places.envs / "1.1", uv="uv", run=run, tool=False, say=lambda line: None, up=lambda *a, **k: up)

    return places, ran, go


FAILS = subprocess.CalledProcessError(1, ["fjotur", "install"])


@pytest.mark.parametrize("up, broken", [(False, {}), (True, {("1.1", "install"): FAILS}), (True, {("1.1", "install"): OSError("blocked")})],
                         ids=["it does not come up", "it could not be installed", "it could not be run at all"])
def test_a_new_version_whose_host_does_not_come_up_is_put_back_for_the_one_before(moving, up, broken):
    places, ran, go = moving
    with pytest.raises(install_release.NotFinished, match=r"did not come up .*The version before \(1\.0\) is put back"):
        go(up, broken)
    assert ran == [("1.1", "install"), ("1.1", "uninstall"), ("1.0", "install")]
    assert places.command().read_text() == "1.0" and places.current() == str(places.envs / "1.0") and not (places.envs / "1.1").exists()


@pytest.mark.parametrize("before", [{}, {("1.0", "install"): subprocess.CalledProcessError(install_release.STARTS_AT_LOGIN, ["fjotur", "install"])}],
                         ids=["one that does not look", "one that says so too"])
def test_where_the_version_before_does_not_end_it_stays_and_that_is_what_is_said(moving, before):
    places, ran, go = moving
    with pytest.raises(install_release.NotFinished, match="did not end.*1.0 is still the version here.*restart the computer.*the same command") as said:
        go(False, {("1.1", "install"): subprocess.CalledProcessError(install_release.STARTS_AT_LOGIN, ["fjotur", "install"]), **before})
    assert "did not come up" not in str(said.value)
    assert ran == [("1.1", "install"), ("1.0", "install")]  # what runs is not told to end again
    assert places.command().read_text() == "1.0" and places.current() == str(places.envs / "1.0") and not (places.envs / "1.1").exists()


def test_where_the_one_before_cannot_be_started_either_that_is_said_once_and_nothing_is_tried_again(moving):
    places, ran, go = moving
    with pytest.raises(install_release.NotFinished, match="could not be started again either.*Restart the computer.*`fjotur install`"):
        go(False, {("1.0", "install"): FAILS})
    assert ran == [("1.1", "install"), ("1.1", "uninstall"), ("1.0", "install")]
    assert places.command().read_text() == "1.1" and places.current() == str(places.envs / "1.1")


def test_with_no_version_before_the_new_one_stays_and_that_is_said(moving):
    places, ran, go = moving
    (places.envs / "command").unlink()
    with pytest.raises(install_release.NotFinished, match="no version before"):
        go(False)
    assert ran == [("1.1", "install")] and places.command().read_text() == "1.1" and places.current() == str(places.envs / "1.1")


def test_a_host_is_up_once_it_has_turned_a_while_and_only_the_new_one_s_word_counts(moving):
    places, *_ = moving
    env, now, file = places.envs / "1.1", [0.0], places.settings / install_release.STARTED

    def says(*words):  # one after another, a second apart
        words = list(words)
        file.unlink(missing_ok=True)  # as the switch does before the new host is started

        def sleep(seconds):
            now[0] += 60
            if words:
                file.write_text(words.pop(0))
        return install_release.came_up(places, env, clock=lambda: now[0], sleep=sleep, say=lambda line: None)

    assert says("not whole", '{"env": "1.0", "turning_s": 50}', '{"env": "1.1", "turning_s": 0}', '{"env": "1.1", "turning_s": 12.0}')
    assert not says('{"env": "1.1", "turning_s": 2.0}')  # it began, and ended: started again and again, it never gets further


def test_what_a_host_writes_is_what_the_upgrade_reads(tmp_path):
    from fjotur.host import started

    assert started.FILE == install_release.STARTED and started.SAID_FOR_S > install_release.UP_FOR_S + started.EVERY_S
    places = install_release.Places(tmp_path / "envs", tmp_path / "bin", tmp_path, windows=False)
    (tmp_path / "settings-path").write_text(str(tmp_path / "host.toml"))
    (tmp_path / "envs" / "1.1").mkdir(parents=True)
    now = [0.0]
    host = started.Started(tmp_path, clock=lambda: now[0], prefix=str(tmp_path / "envs" / "1.1"))
    look = lambda: install_release.came_up(places, tmp_path / "envs" / "1.1", clock=iter([0, 1e9]).__next__, sleep=None, say=None)  # noqa: E731
    host.turn()
    assert not look()
    for now[0] in range(1, 13):
        host.turn()
    assert look()


def test_one_s_word_that_cannot_be_removed_is_gone_back_from_too(moving, monkeypatch):
    places, ran, go = moving
    file, real = places.settings / install_release.STARTED, pathlib.Path.unlink

    def unlink(self, missing_ok=False):
        if self == file:
            raise PermissionError(13, "in use")
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    with pytest.raises(install_release.NotFinished, match="in use.*is put back"):
        go()
    assert places.current() == str(places.envs / "1.0")


def test_one_who_stops_waiting_is_told_which_version_is_here(moving):
    places, *_ = moving
    said = []

    def stopped(*args, **more):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        install_release.switch(places, places.envs / "1.1", uv="uv", run=lambda words: None, tool=False, say=said.append, up=stopped)
    assert places.current() == str(places.envs / "1.1") and "1.1 is the version here now" in said[-1]


@signing
@pytest.mark.parametrize("came, seen", [("up", "1.5.0"), ("put back", None), ("could not be put back", "1.5.0"), ("stopped by hand", "1.5.0"), ("broken", "1.5.0")])
@pytest.mark.parametrize("by", ["the installer", "fjotur upgrade"])
def test_a_release_is_remembered_where_it_is_the_one_that_is_here_afterwards(tmp_path, owner, monkeypatch, came, seen, by):
    import io

    go, uv, places, folder = installing(tmp_path, owner)
    ends = {"put back": install_release.NotFinished("put back"), "could not be put back": install_release.NotFinished("not put back"),
            "stopped by hand": KeyboardInterrupt(), "broken": OSError("anything else")}

    def switch(there, env, **more):  # what the command is at the end, and how that came about
        install_release.link(there, there.envs / "1.4.0-none-1" if came == "put back" else env)
        if came in ends:
            raise ends[came]

    monkeypatch.setattr(install_release, "switch", switch)
    before = (tmp_path / "data" / "envs" / "1.4.0-none-1").resolve()
    (before / "bin").mkdir(parents=True)
    (before / "bin" / "fjotur").write_text("1.4.0")
    (before.parent / "command").write_text(str(before))
    code = None
    try:
        if by == "the installer":
            go()
        else:
            from fjotur.upgrade import upgrade

            (tmp_path / "data" / "uv" / "0.1.0").mkdir(parents=True)
            (tmp_path / "data" / "uv" / "0.1.0" / "uv").write_text("")
            published = {p.name: p.read_bytes() for p in folder.iterdir()}
            code = upgrade(lambda line: None, version="1.4.0", settings_folder=places["settings"], prefix=before, run=uv, said_by_card=lambda: None,
                           opener=lambda url, timeout: io.BytesIO(published[url.rsplit("/", 1)[1]]), listed=lambda _: "", which=lambda name: None,
                           bin_dir=lambda _: places["bin"], trusted=[owner[1]], windows=False, repository="https://r")
    except (SystemExit, KeyboardInterrupt) as end:
        code = end
    assert (code in (None, 0)) is (came == "up")
    found = release_manifest.Seen(places["settings"] / "release-seen.json").newest("stable")
    assert (found and found[0]) == seen


def test_which_version_is_here_is_noted_before_what_changes_the_command_is_started(tmp_path, monkeypatch):
    """What is left running looks whether this is still the version here: started first, it would find the one before."""
    places = windows_places(tmp_path)
    install_release.link(places, places.envs / "1.0")
    real = pathlib.Path.replace

    def in_use(self, target):
        if self == places.command():
            raise PermissionError(13, "in use", str(self), 32)
        return real(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", in_use)
    seen = []
    install_release.link(places, places.envs / "1.1", lambda words: seen.append((places.envs / "command").read_text()))
    assert seen == [str(places.envs / "1.1")]
    assert there(places) == {"fjotur.exe": "1.0"}  # nothing half made is left beside it


def test_a_disk_that_is_full_leaves_the_windows_command_there_was(tmp_path, monkeypatch):
    places = windows_places(tmp_path)
    install_release.link(places, places.envs / "1.0")

    def full(source, target):
        pathlib.Path(target).write_text("ha")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(install_release.shutil, "copy2", full)
    with pytest.raises(OSError, match="No space left"):
        install_release.link(places, places.envs / "1.1", lambda words: pytest.fail("nothing to wait for"))
    assert there(places) == {"fjotur.exe": "1.0"} and places.current() == str(places.envs / "1.0")


@pytest.mark.parametrize("mark", install_release.NOT_KEPT)
def test_a_new_version_does_not_start_a_host_its_owner_stopped(tmp_path, mark):
    places, ran, said = windows_places(tmp_path), [], []
    install_release.link(places, places.envs / "1.0")
    here = tmp_path / "here"
    here.mkdir()
    places.settings.mkdir()
    (places.settings / "settings-path").write_text(str(here / "host.toml"))
    (here / mark).write_text("")
    install_release.switch(places, places.envs / "1.1", uv="uv", run=ran.append, tool=False, say=said.append,
                           up=lambda *args, **more: pytest.fail("no host was started"))
    assert ran == [] and places.current() == str(places.envs / "1.1") and (here / mark).exists()
    assert any("not kept running" in line for line in said)


def test_graphics_no_engine_uses_yet_are_named_not_called_no_card(tmp_path, monkeypatch):
    from fjotur.install_release import graphics_unused

    drm = tmp_path / "drm"
    for card, address, vendor in (("card0", "0000:00:02.0", "0x8086"), ("card1", "0000:03:00.0", "0x1002"), ("card2", "0000:04:00.0", "0x1a03"),
                                  ("card3", "0000:05:00.0", "0x1002")):
        device = tmp_path / "pci" / address
        device.mkdir(parents=True)
        (device / "vendor").write_text(vendor + "\n")
        (drm / card).mkdir(parents=True)
        (drm / card / "device").symlink_to(device)
        (drm / f"{card}-DP-1").mkdir()  # a card's outlets are listed beside it
    lspci = {"0000:00:02.0": '00:02.0 "VGA compatible controller" "Intel Corporation" "AlderLake-S GT1 [UHD Graphics 770]" -r0c "x" "y"',
             "0000:03:00.0": '03:00.0 "VGA compatible controller" "Advanced Micro Devices, Inc. [AMD/ATI]" "Navi 44 [Radeon RX 9060 XT]" "x" "y"',
             "0000:05:00.0": '05:00.0 "VGA compatible controller" "Advanced Micro Devices, Inc. [AMD/ATI]" "Device 7590" "x" "y"'}
    named = ["Intel UHD Graphics 770", "AMD Radeon RX 9060 XT", "an AMD graphics card"]
    assert graphics_unused("linux", lambda words: lspci[words[-1]], drm) == named  # (a server's own screen chip is no card to speak of)
    assert graphics_unused("linux", lambda words: "", drm) == ["an Intel graphics card", "an AMD graphics card"]
    (tmp_path / "pci" / "0000:05:00.0" / "device").write_text("0x7590\n")  # one lspci's table is too old to name, and AMD's names
    (tmp_path / "pci" / "0000:05:00.0" / "revision").write_text("0xc0\n")
    (tmp_path / "amdgpu.ids").write_text("7590,\tC0,\tAMD Radeon RX 9060 XT\n")
    monkeypatch.setattr("fjotur.amd_names.AMD_IDS", (str(tmp_path / "amdgpu.ids"),))
    assert graphics_unused("linux", lambda words: "", drm) == ["an Intel graphics card", "an AMD graphics card", "AMD Radeon RX 9060 XT"]
    assert graphics_unused("linux", lambda words: "", tmp_path / "none") == [] == graphics_unused("darwin", lambda words: "AMD", drm)
    windows = "NVIDIA GeForce RTX 4070 Ti\r\nAMD Radeon(TM) Graphics\r\nIntel(R) UHD Graphics 770\r\nMicrosoft Basic Display Adapter\r\n"
    assert graphics_unused("win32", lambda words: windows, drm) == ["AMD Radeon(TM) Graphics", "Intel(R) UHD Graphics 770"]


def test_windows_programs_are_started_where_they_belong_not_from_the_folder_one_is_in():
    from fjotur.install_release import whole_path

    environ = {"SystemRoot": "D:\\Win", "ProgramFiles": "D:\\Programs"}
    at = lambda name, *here: whole_path([name, "-x"], "win32", environ, lambda path: path in here)  # noqa: E731
    older = "D:\\Programs\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"
    assert at("nvidia-smi", older) == [older, "-x"]
    assert at("nvidia-smi") == ["D:\\Win\\System32\\nvidia-smi.exe", "-x"]  # there or not: never one lying nearby
    assert at("powershell") == ["D:\\Win\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "-x"]
    assert at("C:\\envs\\python.exe") == ["C:\\envs\\python.exe", "-x"] and whole_path(["nvidia-smi"], "linux") == ["nvidia-smi"]


def test_no_windows_program_is_started_by_its_name_alone():
    """Every start of one goes by ``whole_path``, or by a runner that does (``run`` handed in where the host is put
    together): one that asks for an administrator's rights above all."""
    import ast

    source, bare = pathlib.Path(install_release.__file__).parent, []
    runners = {"host/inventory.py", "host/network.py", "host/service.py", "install_release.py"}  # what they are given goes by it
    for path in source.rglob("*.py"):
        name = path.relative_to(source).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        whole = {id(arg) for call in ast.walk(tree) if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "whole_path" for arg in call.args}
        for node in ast.walk(tree):
            if isinstance(node, ast.List) and node.elts and isinstance(node.elts[0], ast.Constant) and id(node) not in whole and name not in runners:
                if str(node.elts[0].value).lower().removesuffix(".exe") in {"powershell", "schtasks", "taskkill", "nvidia-smi", "netsh", "reg", "cmd", "wsl"}:
                    bare.append(f"{name}:{node.lineno}")
        if "Start-Process powershell" in path.read_text(encoding="utf-8"):
            bare.append(f"{name}: Start-Process by name")
    assert bare == []
