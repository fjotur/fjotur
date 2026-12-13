import os
import pathlib

from fjotur import purge
import io

from fjotur.app import main


def run(argv, home, environ=None, **more):
    out = io.StringIO()
    code = main(argv, environ=environ or {}, out=out, system="Darwin", home=home,
                run_host=more.pop("run_host", lambda words: None), **more)
    return code, out.getvalue()


def made(tmp_path):
    home = tmp_path / "home"
    settings = home / "Library" / "Application Support" / "fjotur"
    (settings / "secrets" / "pool").mkdir(parents=True)
    (settings / "host.toml").write_text("machine = 'mbp'\n")
    models = home / "Library" / "Caches" / "fjotur" / "models"
    models.mkdir(parents=True)
    (models / "m.npz").write_bytes(b"x" * 1000)
    env = home / ".local" / "share" / "fjotur" / "envs" / "1.5.0"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "fjotur").write_text("#!")
    (env / "bin" / "fjotur").chmod(0o755)
    (home / "Applications" / "Fjotur.app").mkdir(parents=True)
    (home / ".local" / "bin").mkdir(parents=True)
    command = home / ".local" / "bin" / "fjotur"
    command.symlink_to(env / "bin" / "fjotur")
    (home / ".cache" / "uv").mkdir(parents=True)  # uv's own: not Fjotur's to remove
    return home, settings, command


def test_every_place_fjotur_keeps_is_found_and_uvs_own_are_not(tmp_path):
    home, settings, command = made(tmp_path)
    found = [p.path for p in purge.places("Darwin", {}, home, settings, command)]
    assert found == [settings, home / "Library" / "Caches" / "fjotur", home / ".local" / "share" / "fjotur",
                     home / "Applications" / "Fjotur.app", command]
    other = tmp_path / "other-fjotur"
    other.write_text("not ours")
    assert other not in [p.path for p in purge.places("Darwin", {}, home, settings, other)]


def test_on_windows_the_models_and_the_program_are_one_folder_named_once(tmp_path):
    local = tmp_path / "Local"
    (local / "fjotur" / "envs").mkdir(parents=True)
    (local / "fjotur" / "envs" / "command").write_text("x")
    found = purge.places("Windows", {"LOCALAPPDATA": str(local)}, tmp_path, tmp_path / "Roaming" / "fjotur", None)
    assert [p.path for p in found] == [local / "fjotur"]


def test_purge_lists_asks_and_removes_only_on_a_yes(tmp_path):
    home, settings, command = made(tmp_path)
    environ = {"PATH": str(command.parent)}
    calls = []
    code, said = run(["uninstall", "--purge"], home, environ=environ, run_host=calls.append, ask=lambda prompt: "")
    assert code == 1 and "nothing removed" in said and settings.exists() and "Fjotur.app" in said
    assert calls == [["uninstall-service", "--settings", str(settings / "host.toml")]]
    code, said = run(["uninstall", "--purge"], home, environ=environ, ask=lambda prompt: "y")
    assert code == 0 and not settings.exists() and not command.is_symlink()
    assert not (home / ".local" / "share" / "fjotur").exists() and (home / ".cache" / "uv").exists()
    code, said = run(["uninstall", "--purge", "--yes"], home, environ=environ)
    assert code == 0 and "nothing of Fjotur is left" in said


def test_no_one_to_ask_removes_nothing(tmp_path):
    home, settings, _ = made(tmp_path)

    def nobody(prompt):
        raise EOFError

    code, said = run(["uninstall", "--purge"], home, ask=nobody)
    assert code == 1 and settings.exists()
