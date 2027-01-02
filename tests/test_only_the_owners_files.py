import json
import os
import pathlib
import subprocess
import sys

import pytest

from fjotur import only_the_owners, snapshot

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Windows keeps a user's folders to that user")
ROOT = pathlib.Path(__file__).resolve().parent.parent


def mode(path):
    return path.stat().st_mode & 0o777


def test_what_is_written_is_for_its_owner_alone_and_one_that_was_there_is_closed(tmp_path):
    for name in ("new", "there"):
        path = tmp_path / name
        if name == "there":
            path.write_text("a longer text that was there")
            path.chmod(0o644)
        only_the_owners.write_text(path, "文字\n")
        assert path.read_text(encoding="utf-8") == "文字\n" and mode(path) == 0o600
    snapshot.write(tmp_path / "status.json", {"machine": "m"})
    assert mode(tmp_path / "status.json") == 0o600


def test_fjotur_s_own_folder_is_closed_whole_and_one_of_its_owner_s_choosing_only_where_it_is_fjotur_s(tmp_path):
    folder = tmp_path / "project"
    (folder / "secrets").mkdir(parents=True)
    (folder / "src").mkdir()
    for name in ("host.toml", "status.json", "host.log", "host-2026-12-26.2.log", "package.json", "host-notes.log"):
        (folder / name).write_text("{}")
        (folder / name).chmod(0o644)
    for each in (folder, folder / "secrets", folder / "src"):
        each.chmod(0o755)
    only_the_owners.keep_private(folder / "host.toml", tmp_path / "elsewhere", lambda line: None)
    assert mode(folder) == 0o755 and mode(folder / "src") == 0o755 and mode(folder / "secrets") == 0o700
    assert {name: mode(folder / name) for name in ("host.toml", "status.json", "host.log", "host-2026-12-26.2.log")} == dict.fromkeys(
        ("host.toml", "status.json", "host.log", "host-2026-12-26.2.log"), 0o600)
    assert mode(folder / "package.json") == mode(folder / "host-notes.log") == 0o644  # its owner's
    only_the_owners.keep_private(folder / "host.toml", folder, lambda line: None)
    assert mode(folder) == 0o700 and not only_the_owners.others_come_in(folder)


def test_others_come_in_only_where_every_folder_above_lets_them(monkeypatch, tmp_path):
    inner = tmp_path / "a" / "b"
    inner.mkdir(parents=True)
    real = pathlib.Path.stat

    def stat(self, **how):
        found = real(self, **how)
        if self in (inner, tmp_path / "a") or tmp_path in self.parents:
            return found
        return os.stat_result((0o040755, *tuple(found)[1:10]))  # whatever is above the test's own folder lets them in

    monkeypatch.setattr(pathlib.Path, "stat", stat)
    inner.chmod(0o755), (tmp_path / "a").chmod(0o755)
    assert only_the_owners.others_come_in(inner)
    (tmp_path / "a").chmod(0o700)
    assert not only_the_owners.others_come_in(inner)


def test_the_host_closes_its_folder_as_it_starts_and_one_made_before(tmp_path):
    folder = tmp_path / "home" / ("Library/Application Support/fjotur" if sys.platform == "darwin" else ".config/fjotur")
    folder.mkdir(parents=True)
    folder.chmod(0o755)
    (folder / "host.log").write_text("of the version before\n")
    env = {k: v for k, v in os.environ.items() if k not in ("XDG_CONFIG_HOME", "FJOTUR_SETTINGS")}
    subprocess.run([sys.executable, "-m", "fjotur.host", "run", "--settings", str(folder / "host.toml"), "--log", str(folder / "host.log")], stdin=subprocess.DEVNULL,
                   env={**env, "HOME": str(tmp_path / "home"), "PYTHONPATH": str(ROOT / "src")}, cwd=tmp_path, check=True, timeout=120)
    assert mode(folder) == 0o700 and mode(folder / "host.log") == 0o600 and mode(folder / "secrets") == 0o700
    assert json.loads((folder / "secrets" / "page-token.json").read_text())["token"]
