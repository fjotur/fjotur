"""The upgrade to a commit before it is a release (install/try_upgrade.py) goes the way a release goes."""

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tomllib

import pytest

from fjotur import install_release

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("ssh-keygen") is None or sys.platform == "win32", reason="needs OpenSSH's ssh-keygen; POSIX paths")
def test_it_is_installed_by_the_release_s_code_with_a_key_nothing_else_trusts(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("try_upgrade", ROOT / "install" / "try_upgrade.py")
    trying = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trying)
    asked = []

    def run(words, **more):
        asked.append(words[1:3])
        if words[1:2] == ["build"]:
            (pathlib.Path(words[words.index("--out-dir") + 1]) / "fjotur-9.9.9-py3-none-any.whl").write_bytes(b"wheel")
        if words[1:2] == ["tool"]:
            return subprocess.CompletedProcess(words, 0, stdout=f"{tmp_path / 'bin'}\n")
        if words[0] == "ssh-keygen":
            return subprocess.run(words, **more)
        return subprocess.CompletedProcess(words, 0)

    monkeypatch.setattr(trying.release, "write_lists", lambda project, out, uv: [
        (out / install_release.pylock(b)).write_text(b) for b in ("none", "cu126", "cu132")])
    put = []
    monkeypatch.setattr(install_release, "put_in_place", lambda release, files, places, **more: [
        release.check_file(name, (files / name).read_bytes()) for name in release.files] and put.append((release, places)))
    for name, folder in (("HOME", ""), ("XDG_DATA_HOME", "data"), ("XDG_CONFIG_HOME", "config")):
        monkeypatch.setenv(name, str(tmp_path / folder))
    trying.main(["--uv", "uv"], run=run)
    [(release, places)] = put
    assert release.version == tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert set(release.files) == {"fjotur-9.9.9-py3-none-any.whl", "pylock.none.toml", "pylock.cu126.toml", "pylock.cu132.toml"}
    assert places.envs == (tmp_path / "data" / "fjotur" / "envs").resolve() and places.bin == tmp_path / "bin"
    from fjotur import release_manifest, signed
    assert release.key not in [signed.public_key(line) for line in release_manifest.TRUSTED] and not list(tmp_path.glob("**/key"))
    assert ["build", "--quiet"] in asked and os.environ["HOME"] == str(tmp_path)
