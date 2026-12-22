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
    (places["settings"] / "settings-path").write_text("host.toml")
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
