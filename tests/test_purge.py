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
    assert calls == []  # what ran runs on
    code, said = run(["uninstall", "--purge"], home, environ=environ, run_host=calls.append, ask=lambda prompt: "y")
    assert calls == [["uninstall-service", "--settings", str(settings / "host.toml")]]
    assert code == 0 and not settings.exists() and not command.is_symlink()
    assert not (home / ".local" / "share" / "fjotur").exists() and (home / ".cache" / "uv").exists()
    code, said = run(["uninstall", "--purge", "--yes"], home, environ=environ)
    assert code == 0 and "nothing of Fjotur is left" in said


def test_what_stopping_the_host_took_away_itself_is_not_said_to_be_left(tmp_path):
    import shutil

    home, settings, command = made(tmp_path)
    app = home / "Applications" / "Fjotur.app"
    code, said = run(["uninstall", "--purge", "--yes"], home, environ={"PATH": str(command.parent)}, run_host=lambda words: shutil.rmtree(app))
    assert code == 0 and str(app) in said and "left " not in said and not settings.exists() and not command.is_symlink()


def test_what_the_host_made_after_the_list_and_before_it_stopped_goes_too(tmp_path):
    import shutil

    home, settings, command = made(tmp_path)
    models = home / "Library" / "Caches" / "fjotur"
    shutil.rmtree(models)
    listed = []

    def ask(prompt):
        listed.append(models.exists())
        return "y"

    code, said = run(["uninstall", "--purge"], home, environ={"PATH": str(command.parent)}, ask=ask,
                     run_host=lambda words: (models / "models").mkdir(parents=True))
    assert listed == [False] and code == 0 and not models.exists() and said.count(str(models)) == 1


def test_a_file_that_goes_while_its_folder_is_removed_does_not_hide_that_the_folder_is_still_there(tmp_path):
    def rmtree(path):
        raise FileNotFoundError(2, "No such file or directory", str(path / "host.log"))

    assert "host.log" in purge.remove(purge.Place(tmp_path, "settings"), rmtree, pathlib.Path.unlink)
    assert purge.remove(purge.Place(tmp_path / "gone", "settings"), rmtree, pathlib.Path.unlink) is None


def test_no_one_to_ask_removes_nothing(tmp_path):
    home, settings, _ = made(tmp_path)

    def nobody(prompt):
        raise EOFError

    code, said = run(["uninstall", "--purge"], home, ask=nobody)
    assert code == 1 and settings.exists()


def test_what_the_running_command_holds_is_given_to_be_removed_after_it_ends(tmp_path):
    home, settings, command = made(tmp_path)
    held = home / ".local" / "share" / "fjotur"
    later = []

    def rmtree(path):
        if path == held:
            raise PermissionError(5, "Access is denied")
        import shutil
        shutil.rmtree(path)

    code, said = run(["uninstall", "--purge", "--yes"], home, environ={"PATH": str(command.parent)}, rmtree=rmtree,
                     remove_later=lambda paths: later.append(paths))
    assert code == 0 and later == [[held]] and not settings.exists()
    assert f"{held} is in use by this command: it is removed a moment after this ends" in said and "left " not in said


def test_where_nothing_can_remove_it_later_the_owner_is_told_to(tmp_path):
    home, settings, command = made(tmp_path)
    held = home / ".local" / "share" / "fjotur"

    def rmtree(path):
        if path == held:
            raise PermissionError(5, "Access is denied")
        import shutil
        shutil.rmtree(path)

    code, said = run(["uninstall", "--purge", "--yes"], home, environ={"PATH": str(command.parent)}, rmtree=rmtree,
                     remove_later=lambda paths: "powershell.exe was not found")
    assert code == 1 and f"left {held}" in said and "remove it once this has ended" in said


def test_the_removal_after_exit_waits_for_programs_running_from_its_paths_and_is_started_detached():
    started = []
    paths = [pathlib.Path(r"C:\Users\o'neil\AppData\Local\fjotur"), pathlib.Path(r"C:\Users\o'neil\.local\bin\fjotur.exe")]
    assert purge.remove_after_exit(paths, start=started.append) is None
    argv = started[0]
    assert argv[0] == "powershell.exe" and argv[-2] == "-EncodedCommand"
    import base64
    script = base64.b64decode(argv[-1]).decode("utf-16-le")
    assert r"'C:\Users\o''neil\AppData\Local\fjotur', 'C:\Users\o''neil\.local\bin\fjotur.exe'" in script
    assert "Get-Process" in script and "Remove-Item -LiteralPath $path -Recurse -Force" in script

    def fails(argv):
        raise FileNotFoundError(2, "powershell.exe was not found")

    assert "not found" in purge.remove_after_exit(paths, start=fails)


def test_what_was_not_a_release_is_found_in_uv_s_tool_environment_and_uv_s_other_tools_are_not(tmp_path):
    home = tmp_path / "home"
    settings = home / ".config" / "fjotur"
    settings.mkdir(parents=True)
    tools = home / ".local" / "share" / "uv" / "tools"
    (tools / "fjotur" / "bin").mkdir(parents=True)
    (tools / "fjotur" / "bin" / "fjotur").write_text("#!")
    (tools / "ruff").mkdir()
    (home / ".local" / "bin").mkdir(parents=True)
    command = home / ".local" / "bin" / "fjotur"
    command.symlink_to(tools / "fjotur" / "bin" / "fjotur")
    found = [p.path for p in purge.places("Linux", {}, home, settings, command)]
    assert found == [settings, tools / "fjotur", command]


def test_on_windows_what_was_not_a_release_is_found_by_uv_s_record_of_it_and_another_fjotur_exe_is_not(tmp_path):
    home, roaming, local = tmp_path / "home", tmp_path / "Roaming", tmp_path / "Local"
    settings = roaming / "fjotur"
    settings.mkdir(parents=True)
    tool = roaming / "uv" / "tools" / "fjotur"
    (tool / "Scripts").mkdir(parents=True)
    (home / ".local" / "bin").mkdir(parents=True)
    command = home / ".local" / "bin" / "fjotur.exe"  # uv's launcher: a copy, not a link
    command.write_bytes(b"MZ")
    environ = {"APPDATA": str(roaming), "LOCALAPPDATA": str(local)}
    assert purge.places("Windows", environ, home, settings, command) == [purge.Place(settings, purge.places(
        "Windows", environ, home, settings, None)[0].what)]  # no record of uv's: another program's, left alone
    (tool / "uv-receipt.toml").write_text("[tool]\nrequirements = [{ name = \"fjotur\" }]\n")
    found = [p.path for p in purge.places("Windows", environ, home, settings, command)]
    assert found == [settings, tool, command]


def test_a_no_leaves_fjotur_running_and_a_yes_stops_it_before_anything_goes(tmp_path):
    import io

    from fjotur.app import main

    home, order = tmp_path, []
    settings = home / ".config" / "fjotur" / "host.toml"
    settings.parent.mkdir(parents=True)
    settings.write_text('machine = "mini"\n')

    def uninstall(answer):
        out = io.StringIO()
        code = main(["uninstall", "--purge"], environ={}, out=out, system="Linux", home=home, ask=lambda prompt: answer,
                    run_host=lambda words: order.append(words[0]), rmtree=lambda path: order.append(path.name))
        return code, out.getvalue()

    code, said = uninstall("")
    assert code == 1 and order == [] and settings.exists() and "runs on" in said
    code, said = uninstall("y")
    assert code == 0 and order[0] == "uninstall-service" and "fjotur" in order[1:]
