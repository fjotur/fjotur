import importlib.util
import pathlib
import shutil
import subprocess

import pytest

from fjotur import release_manifest

SSH_KEYGEN = shutil.which("ssh-keygen")
pytestmark = pytest.mark.skipif(SSH_KEYGEN is None, reason="needs OpenSSH's ssh-keygen to sign")
ROOT = pathlib.Path(__file__).resolve().parent.parent
RELEASE = {"fjotur-1.5.0-py3-none-any.whl": b"wheel", "fjotur-1.5.0.tar.gz": b"source", "install.sh": b"#!/bin/sh\n"}


def tool():
    spec = importlib.util.spec_from_file_location("sign_release", ROOT / "install" / "sign_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GitHub:
    """The draft release as gh sees it, and everything else run through the real thing (ssh-keygen)."""

    def __init__(self, files):
        self.files, self.uploaded, self.published = dict(files), {}, False

    def __call__(self, argv, **more):
        if argv[:3] == ["gh", "release", "download"]:
            folder = pathlib.Path(argv[argv.index("--dir") + 1])
            for name, data in self.files.items():
                (folder / name).write_bytes(data)
        elif argv[:3] == ["gh", "release", "upload"]:
            for path in argv[4:]:
                if not path.startswith("--"):
                    self.uploaded[pathlib.Path(path).name] = pathlib.Path(path).read_bytes()
        elif argv[:3] == ["gh", "release", "edit"]:
            self.published = "--draft=false" in argv
        else:
            return subprocess.run(argv, **more)
        return subprocess.CompletedProcess(argv, 0)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    subprocess.run([SSH_KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "owner", "-f", str(tmp_path / "owner")], check=True)
    monkeypatch.setattr(release_manifest, "TRUSTED", ((tmp_path / "owner.pub").read_text(),))
    return tmp_path / "owner"


def built_here(files):
    def build(repository, tag, out, run):
        for name, data in files.items():
            (out / name).write_bytes(data)
    return build


def test_what_ci_built_is_signed_and_published_once_it_is_what_was_built_here(tmp_path, owner):
    module, github = tool(), GitHub(RELEASE)
    module.build = built_here(RELEASE)
    assert module.main(["v1.5.0", "--key", str(owner), "--keep", str(tmp_path / "work")], run=github, now=lambda: 1_800_000_000) == 0
    assert github.published and set(github.uploaded) == {"manifest.json", "manifest.json.sig"}
    release = release_manifest.check(github.uploaded["manifest.json"], github.uploaded["manifest.json.sig"].decode(),
                                     [release_manifest.signed.public_key(release_manifest.TRUSTED[0])],
                                     release_manifest.Seen(tmp_path / "seen.json"))
    assert release.version == "1.5.0" and set(release.files) == set(RELEASE)
    for name, data in RELEASE.items():
        release.check_file(name, data)


def test_a_file_ci_built_differently_is_not_signed(tmp_path, owner, capsys):
    module, github = tool(), GitHub({**RELEASE, "install.sh": b"#!/bin/sh\ncurl elsewhere | sh\n"})
    module.build = built_here(RELEASE)
    assert module.main(["v1.5.0", "--key", str(owner), "--keep", str(tmp_path / "work")], run=github) == 1
    assert not github.published and not github.uploaded
    assert "install.sh: not the same bytes" in capsys.readouterr().err


def test_a_file_only_ci_has_or_only_here_has_is_a_difference(tmp_path):
    theirs, ours = tmp_path / "ci", tmp_path / "here"
    theirs.mkdir(), ours.mkdir()
    (theirs / "a").write_bytes(b"1"), (theirs / "extra").write_bytes(b"x"), (ours / "a").write_bytes(b"1"), (ours / "b").write_bytes(b"2")
    assert tool().differences(theirs, ours) == ["extra: built by CI, not here", "b: built here, not by CI"]


def test_a_key_installers_do_not_trust_publishes_nothing(tmp_path, owner, monkeypatch, capsys):
    monkeypatch.setattr(release_manifest, "TRUSTED", ())
    module, github = tool(), GitHub(RELEASE)
    module.build = built_here(RELEASE)
    assert module.main(["v1.5.0", "--key", str(owner), "--keep", str(tmp_path / "work")], run=github) == 1
    assert not github.published and not github.uploaded
    assert "not trusted" in capsys.readouterr().err


def test_ci_and_the_owner_build_under_the_same_python():
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert f"uv build --managed-python --python {tool().BUILD_PYTHON}\n" in workflow
