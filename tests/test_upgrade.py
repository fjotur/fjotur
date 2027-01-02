import io
import pathlib
import shutil
import subprocess

import pytest

from fjotur import install_release, release_manifest
from fjotur.upgrade import upgrade

SSH_KEYGEN = shutil.which("ssh-keygen")
pytestmark = pytest.mark.skipif(SSH_KEYGEN is None, reason="needs OpenSSH's ssh-keygen to sign")
REPOSITORY = "https://releases.example"
LISTS = {install_release.pylock(b): f"# {b}\n".encode() for b in ("none", "cu126", "cu132")}


class Uv:
    def __init__(self):
        self.asked = []

    def __call__(self, words):
        self.asked.append([str(w) for w in words])
        if words[1:2] == ["venv"]:
            (pathlib.Path(words[-1]) / "bin").mkdir(parents=True)
            (pathlib.Path(words[-1]) / "bin" / "fjotur").write_text("#!/bin/sh\n")


@pytest.fixture
def machine(tmp_path):
    """A machine its installer set up with 1.5.0, and a place publishing releases signed by the owner's key."""
    subprocess.run([SSH_KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "owner", "-f", str(tmp_path / "owner")], check=True)
    data = tmp_path / "data" / "fjotur"
    env = data / "envs" / "1.5.0-none-1"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "fjotur").write_text("#!/bin/sh\n")
    (data / "envs" / "command").write_text(str(env))
    (data / "uv" / "0.13.13").mkdir(parents=True)
    (data / "uv" / "0.13.13" / "uv").write_text("")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "fjotur").symlink_to(env / "bin" / "fjotur")
    published = {}

    def publish(version, files):
        manifest = release_manifest.write(version, files)
        (tmp_path / "manifest.json").write_bytes(manifest)
        (tmp_path / "manifest.json.sig").unlink(missing_ok=True)
        subprocess.run([SSH_KEYGEN, "-q", "-Y", "sign", "-f", str(tmp_path / "owner"), "-n", "fjotur-release",
                        str(tmp_path / "manifest.json")], check=True, capture_output=True)
        published[f"{REPOSITORY}/releases/latest/download/manifest.json"] = manifest
        published[f"{REPOSITORY}/releases/latest/download/manifest.json.sig"] = (tmp_path / "manifest.json.sig").read_bytes()
        for name, data in files.items():
            published[f"{REPOSITORY}/releases/download/v{version}/{name}"] = data

    def opener(url, timeout):
        if url not in published:
            raise OSError(f"404 {url}")
        return io.BytesIO(published[url])

    said, uv = [], Uv()

    def go(version="1.5.0"):
        return upgrade(said.append, version=version, settings_folder=tmp_path / "settings", prefix=env, opener=opener,
                       run=uv, said_by_card=lambda: None, listed=lambda _: "", which=lambda name: None,
                       bin_dir=lambda _: tmp_path / "bin", trusted=[(tmp_path / "owner.pub").read_text()],
                       windows=False, repository=REPOSITORY)

    return go, publish, said, uv, tmp_path, data


def test_a_newer_signed_release_is_installed_beside_this_one(machine):
    go, publish, said, uv, tmp_path, data = machine
    publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
    assert go() == 0
    new = (data / "envs" / "1.6.0-none-1").resolve()
    assert (tmp_path / "bin" / "fjotur").resolve() == new / "bin" / "fjotur"
    assert (data / "envs" / "1.5.0-none-1").exists()  # the one before stays, to go back to
    assert release_manifest.Seen(tmp_path / "settings" / "release-seen.json").newest("stable")[0] == "1.6.0"
    assert "upgraded to 1.6.0" in said[-1]


def test_the_newest_already_here_installs_nothing(machine):
    go, publish, said, uv, *_ = machine
    publish("1.5.0", {"fjotur-1.5.0-py3-none-any.whl": b"wheel", **LISTS})
    assert go() == 0 and uv.asked == [] and "is the newest" in said[-1]


def test_a_changed_file_is_not_installed(machine):
    go, publish, said, uv, tmp_path, data = machine
    publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
    import fjotur.upgrade

    real = fjotur.upgrade.fetch

    def tampered(opener, url, into):
        real(opener, url, into)
        if url.endswith(".whl"):
            into.write_bytes(b"another wheel")

    fjotur.upgrade.fetch = tampered
    try:
        assert go() == 2
    finally:
        fjotur.upgrade.fetch = real
    assert uv.asked == [] and "not the file release 1.6.0 signed" in said[-2]
    # who changed that file could have changed the installer beside it, which nothing checks: it is not offered
    assert "do not install Fjotur again for now" in said[-1] and not any("install.sh" in line for line in said)
    assert (tmp_path / "bin" / "fjotur").resolve() == (data / "envs" / "1.5.0-none-1" / "bin" / "fjotur").resolve()


@pytest.mark.parametrize("wrong", ["another key", "older than was seen"])
def test_a_release_its_owner_did_not_sign_or_an_old_one_offers_no_other_way_in(machine, wrong):
    go, publish, said, uv, tmp_path, data = machine
    if wrong == "another key":
        real = (tmp_path / "owner.pub").read_text()
        subprocess.run([SSH_KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "x", "-f", str(tmp_path / "other")], check=True)
        (tmp_path / "other").rename(tmp_path / "owner")
        (tmp_path / "other.pub").rename(tmp_path / "owner.pub")
        publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
        (tmp_path / "owner.pub").write_text(real)
    else:
        release_manifest.Seen(tmp_path / "settings" / "release-seen.json").accept(release_manifest.Release("1.7.0", "stable", 1, 2, {}, b""))
        publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
    assert go() == 2 and uv.asked == [] and "do not install Fjotur again for now" in said[-1]
    assert not any("install.sh" in line for line in said)


def test_a_release_that_is_its_owner_s_and_could_not_be_installed_offers_the_install_command(machine):
    go, publish, said, uv, tmp_path, data = machine
    publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
    asked = uv.__class__.__call__

    class Failing(uv.__class__):
        def __call__(self, words):
            if words[1:3] == ["pip", "install"]:
                raise subprocess.CalledProcessError(1, words)
            return asked(self, words)

    uv.__class__ = Failing
    assert go() == 2 and "uv could not install it" in said[-2] and f"{REPOSITORY}/releases/latest/download/install.sh | sh" in said[-1]
    assert (tmp_path / "bin" / "fjotur").resolve() == (data / "envs" / "1.5.0-none-1" / "bin" / "fjotur").resolve()


@pytest.mark.parametrize("kept_back", ["manifest.json", "fjotur-1.6.0-py3-none-any.whl", "pylock.none.toml"])
def test_a_release_not_all_of_which_can_be_fetched_is_tried_again_later_and_no_other_way_in_is_offered(machine, monkeypatch, kept_back):
    go, publish, said, uv, *_ = machine
    publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
    import fjotur.upgrade

    real = fjotur.upgrade.fetch

    def fetch(opener, url, into):
        if url.endswith("/" + kept_back):
            raise OSError(f"404 {url}")
        real(opener, url, into)

    monkeypatch.setattr(fjotur.upgrade, "fetch", fetch)
    assert go() == 2 and uv.asked == [] and "404" in said[-2] and "try again later" in said[-1]
    assert not any("install.sh" in line for line in said)


def test_a_fjotur_its_installer_did_not_put_here_says_to_run_the_installer(tmp_path):
    said = []
    assert upgrade(said.append, version="1.5.0", settings_folder=tmp_path, prefix=tmp_path / ".venv") == 2
    assert "install.sh | sh" in said[-1] or "install.ps1 | iex" in said[-1]


def test_a_download_that_breaks_off_is_said_and_the_version_here_goes_on(tmp_path):
    import http.client

    from fjotur.upgrade import fetch

    class BreaksOff(io.BytesIO):
        def read(self, size=-1):
            raise http.client.IncompleteRead(b"abc", 100)

    with pytest.raises(OSError, match="broke off"):  # what an upgrade says and goes on from, as any failure to download
        fetch(lambda url, timeout: BreaksOff(), "https://example.invalid/manifest.json", tmp_path / "manifest.json")


def test_a_connection_that_ends_early_is_a_download_that_broke_off_and_a_whole_file_that_differs_is_not(tmp_path):
    """The first is the network's doing, and to be tried again; what came whole goes on to be checked as it is."""
    from fjotur.upgrade import fetch

    class Answer(io.BytesIO):
        def __init__(self, data, length):
            super().__init__(data)
            self.headers = {} if length is None else {"Content-Length": str(length)}

    into = tmp_path / "fjotur.whl"
    with pytest.raises(OSError, match="broke off .3 of 10 bytes."):
        fetch(lambda url, timeout: Answer(b"abc", 10), "https://example.invalid/x", into)
    for length in (3, None, "", "many", "-1"):  # and what is no length says nothing of it
        fetch(lambda url, timeout, length=length: Answer(b"abc", length), "https://example.invalid/x", into)
        assert into.read_bytes() == b"abc"


@pytest.mark.parametrize("stopped", [None, install_release.STOPPED, install_release.LEFT])
def test_once_upgraded_the_new_version_opens_its_page_where_its_host_is_kept_running(machine, monkeypatch, stopped):
    go, publish, said, uv, tmp_path, data = machine
    publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
    new = data / "envs" / "1.6.0-none-1"
    monkeypatch.setattr(install_release, "put_in_place", lambda *a, **k: new)
    assert go() == 0 and uv.asked == []  # never kept running here: there is no page to open
    (tmp_path / "settings").mkdir(exist_ok=True)
    (tmp_path / "settings" / "settings-path").write_text(str(tmp_path / "settings" / "host.toml"))
    if stopped:
        (tmp_path / "settings" / stopped).write_text("")
    assert go() == 0 and uv.asked == ([] if stopped else [[str(new / "bin" / "fjotur"), "open", "--wait"]])


def test_a_page_that_does_not_open_leaves_the_upgrade_done(machine, monkeypatch):
    go, publish, said, uv, tmp_path, data = machine
    publish("1.6.0", {"fjotur-1.6.0-py3-none-any.whl": b"new wheel", **LISTS})
    monkeypatch.setattr(install_release, "put_in_place", lambda *a, **k: data / "envs" / "1.6.0-none-1")
    monkeypatch.setattr(install_release, "runs_here", lambda places: True)
    monkeypatch.setattr(Uv, "__call__", lambda self, words: (_ for _ in ()).throw(subprocess.CalledProcessError(2, words)))
    assert go() == 0 and any("upgraded to 1.6.0" in line for line in said) and "fjotur open" in said[-1]
