"""What the install check runs before a tag (install/try_release.py) is the installer a release publishes, but for whose
signature it believes and where its files come from."""

import base64
import importlib.util
import io
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

import pytest

from fjotur import install_release, release_manifest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("try_release", ROOT / "install" / "try_release.py")
trying = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trying)
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOFjKzjpWF9/MAwoH307+drxzvLI9e1qWPYTBIKphnpm try"
HERE = "http://127.0.0.1:1"


def carried(text):
    [code] = re.findall(r"(?:FJOTUR_CHECKER=|\$checker = )'([A-Za-z0-9+/=]+)'", text)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(code))) as made:
        return {name: made.read(name).decode() for name in made.namelist()}, code


def test_the_installers_tried_are_the_published_ones_but_for_the_key_believed_and_the_address(tmp_path):
    package = ROOT / "src" / "fjotur"
    tried = trying.installers("9.9.9", HERE, trying.believing(package, KEY, tmp_path / "copy"))
    values = {"SOURCE": trying.release.wheel_address("9.9.9"), "RELEASE": "v9.9.9", "CHECKER": trying.release.checker(package)}
    assert set(tried) == {"install.sh", "install.ps1"}
    for name, text in tried.items():
        published = trying.release.published(name, (ROOT / "install" / name).read_text(encoding="utf-8"), values)
        ours, theirs = carried(text), carried(published)
        assert text.replace(ours[1], theirs[1]).replace(HERE, trying.release.REPOSITORY) == published
        assert set(ours[0]) == set(theirs[0])
        [other] = [part for part in ours[0] if ours[0][part] != theirs[0][part]]
        assert other == "fjotur/release_manifest.py"
        lines = [set(code[0][other].splitlines()) for code in (ours, theirs)]
        assert lines[0] - lines[1] == {f'    "{KEY}",'} and lines[1] - lines[0] == {f'    "{key}",' for key in release_manifest.TRUSTED}


def test_what_is_to_be_changed_is_there_exactly_once():
    with pytest.raises(SystemExit, match="2 times"):
        trying.once("a a", "a", "b")
    with pytest.raises(SystemExit, match="0 times"):
        trying.once("", "a", "b")


def test_it_runs_on_github_s_machines_only():
    with pytest.raises(SystemExit, match="only GitHub's"):
        trying.main([], run=lambda *a, **k: pytest.fail("nothing is to be run"), environ={})


@pytest.mark.skipif(shutil.which("ssh-keygen") is None or sys.platform == "win32", reason="needs OpenSSH's ssh-keygen; POSIX's shell")
@pytest.mark.parametrize("spoil, refused", [(None, None), ("wheel", "not the file"), ("key", None), ("expired", "expired")])
def test_the_release_made_is_taken_and_a_spoiled_one_refused_by_the_code_it_carries(tmp_path, monkeypatch, spoil, refused):
    seen = {}

    def run(words, **more):
        if words[0] == "ssh-keygen":
            return subprocess.run(words, **more)
        if words[:2] == ["uv", "build"]:
            (pathlib.Path(words[words.index("--out-dir") + 1]) / "fjotur-9.9.9-py3-none-any.whl").write_bytes(b"the wheel" * 9)
            return None
        address = re.search(r"http://127\.0\.0\.1:\d+", words).group()  # the command a person pastes: what it does, in short
        import urllib.request

        def get(path):
            return urllib.request.urlopen(f"{address}/releases/{path}", timeout=10).read()

        parts, _ = carried(get("latest/download/install.sh").decode())
        for name, text in parts.items():
            (tmp_path / "check" / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "check" / name).write_text(text)
        files = tmp_path / "download"
        files.mkdir()
        for name in ("manifest.json", "manifest.json.sig", "pylock.none.toml", "fjotur-9.9.9-py3-none-any.whl"):
            (files / name).write_bytes(get(f"download/v9.9.9/{name}"))
        seen["checked"] = subprocess.run([sys.executable, "-I", str(tmp_path / "check"), "check", "--files", str(files), "--seen", str(tmp_path / "seen")],
                                         capture_output=True, text=True)
        manifest = release_manifest.json.loads((files / "manifest.json").read_text())
        wheel = (files / "fjotur-9.9.9-py3-none-any.whl").read_bytes()
        seen["wheel"] = release_manifest.hashlib.sha256(wheel).hexdigest() == manifest["files"]["fjotur-9.9.9-py3-none-any.whl"]["sha256"]
        return subprocess.CompletedProcess(words, 0)

    monkeypatch.setattr(trying.release, "write_lists", lambda project, out: [(out / install_release.pylock(b)).write_text(b) for b in ("none", "cu126", "cu132")])
    monkeypatch.setattr(trying.tempfile, "tempdir", str(tmp_path / "temporary"))
    (tmp_path / "temporary").mkdir()
    assert trying.main(["--spoil", spoil] if spoil else [], run=run, environ={"GITHUB_ACTIONS": "true"}) == 0
    assert (seen["checked"].returncode == 0) is (spoil in (None, "wheel")), seen["checked"].stderr
    assert seen["wheel"] is (spoil != "wheel")
    if spoil == "expired":
        assert refused in seen["checked"].stderr
    assert not list((tmp_path / "temporary").iterdir())  # the key, the installers and the files are gone


def test_only_a_file_of_the_release_is_given_and_nothing_beside_or_above_its_folder(tmp_path):
    asked = trying.Files.__new__(trying.Files)
    asked.directory = str(tmp_path)
    assert asked.translate_path("/releases/latest/download/fjotur-1.0-py3-none-any.whl") == str(tmp_path / "fjotur-1.0-py3-none-any.whl")
    for path in ("..", ".", ".hidden", "../key", "%2e%2e", "a/../../key"):
        assert asked.translate_path(f"/releases/latest/download/{path}") == asked.translate_path(f"/releases/download/v1.0/{path}") == str(tmp_path / "not here")
