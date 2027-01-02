import io
import os
import pathlib

import pytest

from fjotur import purge
from fjotur.app import main


def run(argv, home, environ=None, **more):
    out = io.StringIO()
    more.setdefault("temporary", home / "nothing here")  # never this machine's own temporary folder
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


def windows(tmp_path):
    """A home as the Windows installer leaves it, and what Windows would not delete or move while the command runs."""
    home = tmp_path / "home"
    data, roaming = home / "AppData" / "Local" / "fjotur", home / "AppData" / "Roaming" / "fjotur"
    scripts = data / "envs" / "1.12.0-none" / "Scripts"
    for folder in (scripts, data / "models", data / "uv" / "0", roaming / "secrets", home / ".local" / "bin"):
        folder.mkdir(parents=True)
    for file in (scripts / "python.exe", scripts / "other.exe", data / "models" / "m.npz", data / "uv" / "0" / "uv.exe", data / "envs" / "command", roaming / "host.toml"):
        file.write_text("old")
    command = home / ".local" / "bin" / "fjotur.exe"
    command.write_text("old")
    command.chmod(0o755)
    environ = {"LOCALAPPDATA": str(data.parent), "APPDATA": str(roaming.parent), "PATH": str(command.parent)}
    return home, data, command, environ, {scripts / "python.exe", command}


class Runs:
    """Windows with programs running from ``files``: they are not deleted, no folder that holds one is moved whole, and
    they are moved one by one but for those in ``fixed``, and for the ``fjotur.exe`` that runs, which stays where it is
    (seen on Windows 10.0.26300: WinError 32)."""

    def __init__(self, files, fixed=()):
        self.files, self.fixed = set(files), {*fixed, *(file for file in files if file.name == "fjotur.exe")}

    def rmtree(self, path):
        for child in sorted(path.rglob("*"), reverse=True):
            if child in self.files:
                raise PermissionError(13, "Access is denied", str(child))
            child.rmdir() if child.is_dir() else child.unlink()
        path.rmdir()

    def unlink(self, path):
        if path in self.files:
            raise PermissionError(13, "Access is denied", str(path))
        path.unlink()

    def rename(self, path, to):
        if path in self.fixed or any(file.is_relative_to(path) and file != path for file in self.files):
            raise PermissionError(13, "Access is denied", str(path))
        os.rename(path, to)
        self.files = {to if file == path else file for file in self.files}


REMOVE = purge.remove


def uninstall(home, environ, runs, start, monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(purge, "remove", lambda place, rmtree, unlink: REMOVE(place, runs.rmtree, runs.unlink))
    monkeypatch.setattr("shutil.which", lambda name, path=None: str(pathlib.Path(path) / "fjotur.exe") if path and (pathlib.Path(path) / "fjotur.exe").exists() else None)
    code = main(["uninstall", "--purge", "--yes"], environ=environ, out=out, system="Windows", home=home, temporary=home / "nothing here",
                run_host=lambda words: None, remove_later=lambda paths, **known: purge.remove_after_exit(paths, start, rename=runs.rename, sleep=lambda s: None, **known))
    return code, out.getvalue()


def script_of(argv):
    import base64

    return base64.b64decode(argv[-1]).decode("utf-16-le")


def named(script):
    """The paths a removal after exit is given."""
    import re

    line = next(line for line in script.splitlines() if line.startswith("$paths"))
    return [pathlib.Path(found.replace("''", "'")) for found in re.findall(r"'((?:[^']|'')*)'", line)]


def deletes(script):
    """What the removal after exit does once the programs have ended (its PowerShell is run on a Windows by hand)."""
    import shutil

    for path in named(script):
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    if "Test-Removed" not in script:
        return
    exe, note = (pathlib.Path(next(line for line in script.splitlines() if line.startswith(f"${name} = "))[len(name) + 5:-1].replace("''", "'"))
                 for name in ("exe", "note"))
    if note.exists() and note.read_text().strip() == "removed":
        exe.unlink(missing_ok=True)
        note.unlink()
        for folder in (note.parent, note.parent.parent):
            if not os.listdir(folder):
                folder.rmdir()


def install(data, command):
    (data / "envs" / "1.12.0-none").mkdir(parents=True)
    (data / "envs" / "1.12.0-none" / "new").write_text("new")
    (data / "envs" / "command").write_text("new")  # by which the command is known for Fjotur's own
    command.write_text("new")


def test_what_the_running_command_holds_is_out_of_the_way_when_it_ends_and_deleted_after(tmp_path, monkeypatch):
    home, data, command, environ, held = windows(tmp_path)
    started = []
    code, said = uninstall(home, environ, Runs(held), started.append, monkeypatch)
    assert code == 0 and "left " not in said and said.count("deleted a moment after this ends") == 2
    assert command.exists() and [str(path.relative_to(data)) for path in data.rglob("*")] == ["envs", os.path.join("envs", "command")]  # the one thing that cannot be moved, and its note
    assert not (home / "AppData" / "Roaming" / "fjotur").exists()
    asides = named(script_of(started[0]))
    assert [path.parent for path in asides] == [data.parent] and all(purge.ASIDE.fullmatch(path.name) for path in asides)
    deletes(script_of(started[0]))
    assert os.listdir(data.parent) == [] and os.listdir(command.parent) == []


def test_what_is_installed_right_after_is_not_touched_whether_the_old_programs_have_ended_or_not(tmp_path, monkeypatch):
    home, data, command, environ, held = windows(tmp_path)
    started = []
    uninstall(home, environ, Runs(held), started.append, monkeypatch)
    install(data, command)  # before anything of the old has been deleted
    script = script_of(started[0])
    deletes(script)
    assert (data / "envs" / "1.12.0-none" / "new").read_text() == "new" and command.read_text() == "new"
    assert data not in named(script) and command not in named(script)
    deletes(script)  # and tried again after it
    assert (data / "envs" / "1.12.0-none" / "new").exists() and command.exists()


def test_what_cannot_be_moved_stays_is_said_and_is_never_handed_on(tmp_path, monkeypatch):
    home, data, command, environ, held = windows(tmp_path)
    stuck = data / "envs" / "1.12.0-none" / "Scripts" / "python.exe"
    started = []
    code, said = uninstall(home, environ, Runs(held, fixed={stuck}), started.append, monkeypatch)
    assert code == 1 and f"left {stuck}: " in said and f"{data} is in use by this command" not in said and f"{command} is in use by this command" in said
    deletes(script_of(started[0]))
    assert stuck.exists() and not stuck.is_relative_to(named(script_of(started[0]))[0]) and not command.exists()
    code, said = uninstall(home, environ, Runs(()), started.append, monkeypatch)  # the next removal takes it
    assert code == 0 and os.listdir(data.parent) == [] and os.listdir(command.parent) == []


def test_where_nothing_can_delete_it_later_it_is_said_and_the_next_removal_takes_it(tmp_path, monkeypatch):
    home, data, command, environ, held = windows(tmp_path)

    def fails(argv):
        raise FileNotFoundError(2, "powershell.exe was not found")

    code, said = uninstall(home, environ, Runs(held), fails, monkeypatch)
    assert code == 1 and said.count("powershell.exe was not found") == 2 and "removed the rest" in said and command.exists()
    install(data, command)
    code, said = uninstall(home, environ, Runs(()), fails, monkeypatch)
    assert code == 0 and "left by an earlier removal" in said and os.listdir(data.parent) == [] and os.listdir(command.parent) == []


def test_a_command_that_had_to_stay_is_still_known_for_fjotur_s_own(tmp_path, monkeypatch):
    from fjotur.install_release import Places, ours

    home, data, command, environ, held = windows(tmp_path)
    code, said = uninstall(home, environ, Runs(held), lambda argv: None, monkeypatch)
    assert code == 0 and f"{command} is in use by this command" in said and command.exists()
    assert ours(Places(data / "envs", command.parent, home / "settings", True), command, tool=False)  # the installer takes its place
    code, said = uninstall(home, environ, Runs(()), lambda argv: None, monkeypatch)
    assert code == 0 and str(command) in said and not data.exists() and not command.exists()


@pytest.mark.parametrize("fails", [False, True])
def test_the_uninstall_runs_to_its_end_with_its_own_package_moved_away(tmp_path, fails):
    import shutil
    import subprocess
    import sys

    import fjotur

    home, data, command, environ, _ = windows(tmp_path)
    packages = data / "envs" / "1.12.0-none" / "Lib" / "site-packages"
    shutil.copytree(pathlib.Path(fjotur.__file__).parent, packages / "fjotur", ignore=shutil.ignore_patterns("__pycache__"))
    program = """
import pathlib, sys
sys.path.insert(0, sys.argv[1])
sys.dont_write_bytecode = True
from fjotur import app, purge
assert pathlib.Path(app.__file__).is_relative_to(sys.argv[1])
def held(path):
    raise PermissionError(13, "in use")
def start(argv):
    assert not pathlib.Path(app.__file__).exists()
    if sys.argv[4] == "True":
        raise FileNotFoundError(2, "powershell.exe was not found")
home = pathlib.Path(sys.argv[2])
sys.exit(app.main(["uninstall", "--purge", "--yes"], environ={"LOCALAPPDATA": sys.argv[3], "APPDATA": str(home / "AppData" / "Roaming"), "PATH": ""},
                  system="Windows", home=home, temporary=home / "nothing here", run_host=lambda words: None, rmtree=held,
                  remove_later=lambda paths, **known: purge.remove_after_exit(paths, start, **known)))
"""
    ran = subprocess.run([sys.executable, "-c", program, str(packages), str(home), str(data.parent), str(fails)], capture_output=True, text=True,
                         cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""}, timeout=60)
    assert ran.stderr == "" and ran.returncode == int(fails) and "removed" in ran.stdout and not data.exists()


def test_only_what_a_removal_named_itself_is_taken_for_left_by_one(tmp_path):
    home, data, command, environ, _ = windows(tmp_path)
    elsewhere = tmp_path / "photos"
    elsewhere.mkdir()
    for name in ("fjotur-removed-", "fjotur-removed-0123456", "fjotur-removed-0123456z", "my-fjotur-removed-01234567"):
        (data.parent / name).mkdir()
    (data.parent / "fjotur-removed-89abcdef").symlink_to(elsewhere)
    (data.parent / "fjotur-removed-01234567").mkdir()
    found = [place.path.name for place in purge.places("Windows", environ, home, home / "AppData" / "Roaming" / "fjotur", command)]
    assert [name for name in found if "removed" in name] == ["fjotur-removed-01234567"]


def test_a_link_is_moved_as_itself_and_what_it_points_to_stays(tmp_path):
    photos, old = tmp_path / "photos", tmp_path / "fjotur"
    photos.mkdir()
    (photos / "one.jpg").write_text("mine")
    old.mkdir()
    (old / "held.exe").write_text("old")
    (old / "models").symlink_to(photos)
    runs = Runs({old / "held.exe"})
    aside = purge.beside(old)
    assert purge.move_aside(old, aside, runs.rename) == [] and not old.exists()
    assert (aside / "models").is_symlink() and (photos / "one.jpg").read_text() == "mine"


def test_a_file_held_for_a_moment_is_tried_again(tmp_path):
    old, tries = tmp_path / "fjotur.exe", []
    old.write_text("old")

    def rename(path, to):
        tries.append(path)
        if len(tries) < 3:
            raise PermissionError(13, "in use")
        os.rename(path, to)

    assert purge.remove_after_exit([old], lambda argv: None, rename=rename, sleep=lambda s: None) == [] and not old.exists() and len(tries) == 3


def test_the_command_is_deleted_in_its_place_only_while_it_is_the_removed_one(tmp_path, monkeypatch):
    home, data, command, environ, held = windows(tmp_path)
    started = []
    uninstall(home, environ, Runs(held), started.append, monkeypatch)
    script = script_of(started[0])
    assert f"$exe = '{command}'\n" in script and f"$note = '{data / 'envs' / 'command'}'\n" in script
    guarded = script[script.index("    if (Test-Removed) {"):]
    assert script.count("[IO.File]::Delete($exe)") == guarded.count("[IO.File]::Delete($exe)") == 1 and "-eq 'removed'" in script
    assert guarded.index("Delete($exe)") < guarded.index("Exists($exe)") < guarded.index("Delete($note)")  # known for Fjotur's own until it is gone
    assert guarded.count(", $false)") == 2  # its two folders, never with anything in them
    install(data, command)
    deletes(script)
    assert command.read_text() == "new" and (data / "envs" / "command").read_text() == "new"


def test_another_file_that_cannot_be_moved_is_never_left_to_be_deleted_in_its_place(tmp_path):
    other, command, started = tmp_path / "other.exe", tmp_path / "fjotur.exe", []

    def rename(path, to):
        raise PermissionError(13, "in use")

    for path in (other, command):
        path.write_text("old")
    assert [path for path, _ in purge.remove_after_exit([other], started.append, rename=rename, sleep=lambda s: None, command=command, note=tmp_path / "note")] == [other]
    assert not started
    assert purge.remove_after_exit([command], started.append, rename=rename, sleep=lambda s: None, command=command, note=tmp_path / "note") == [] and len(started) == 1


def test_the_removal_after_exit_waits_for_this_command_alone_and_quotes_what_it_is_given():
    script = purge.after_exit_script([pathlib.Path(r"C:\Users\o'neil\AppData\Local\fjotur-removed-01234567")], 4321)
    assert r"$paths = @('C:\Users\o''neil\AppData\Local\fjotur-removed-01234567')" in script
    assert "Get-Process -Id 4321\n" in script and "WaitForExit(300000)" in script and ".Path" not in script
    assert "[IO.Directory]::Delete($path, -not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint))" in script  # a link: itself alone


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


ENGINE = "0123456789abcdef.so"


def a_shared_folder(tmp_path):
    """A temporary folder every account may write to, with what earlier versions left of this user's and what is not that."""
    shared, me = tmp_path / "shared", os.getuid()
    shared.mkdir()
    ours = [shared / f"integer_forward_{me}_{ENGINE}", shared / f"integer_forward_{me}_0123456789abcdef.4711.so"]
    for path in ours:
        path.write_bytes(b"an engine")
    elsewhere = tmp_path / "kept.so"
    elsewhere.write_text("not Fjotur's")
    link, folder = shared / f"integer_forward_{me}_fedcba9876543210.so", shared / f"integer_forward_{me}_aaaaaaaaaaaaaaaa.so"
    link.symlink_to(elsewhere)
    folder.mkdir()
    (folder / f"integer_forward_{me}_{ENGINE}").write_text("in a folder of that name")
    others = [shared / f"integer_forward_{me + 1}_{ENGINE}", shared / f"integer_forward_{me}_notes.txt", shared / f"integer_forward_{me}0_{ENGINE}",
              shared / f"my_integer_forward_{me}_{ENGINE}"]
    for path in others:
        path.write_text("another's")
    (shared / "deeper").mkdir()
    (shared / "deeper" / f"integer_forward_{me}_{ENGINE}").write_text("not in the folder itself")
    return shared, ours, [link, elsewhere, folder, folder / f"integer_forward_{me}_{ENGINE}", *others, shared / "deeper" / f"integer_forward_{me}_{ENGINE}"]


def test_only_this_users_own_engine_files_of_earlier_versions_are_taken_from_the_temporary_folder(tmp_path):
    shared, ours, rest = a_shared_folder(tmp_path)
    assert purge.old_engines(shared) == sorted(ours)
    assert purge.old_engines(shared, os.getuid() + 1) == []  # named as that account's, and not that account's
    assert purge.remove_old_engines(shared) == []
    assert not any(path.exists() for path in ours) and all(os.path.lexists(path) for path in rest)
    assert purge.old_engines(shared) == [] == purge.old_engines(tmp_path / "no such folder")


def test_taking_fjotur_off_names_them_and_goes_on_where_one_cannot_be_removed(tmp_path, monkeypatch):
    import shutil

    home, settings, command = made(tmp_path)
    shared, ours, rest = a_shared_folder(tmp_path)
    words = ["uninstall", "--purge"]
    code, said = run(words, home, environ={"PATH": str(command.parent)}, ask=lambda prompt: "n", temporary=shared)
    assert code == 1 and f"{shared}: 2 files named integer_forward_" in said and all(path.exists() for path in ours)
    unlink = pathlib.Path.unlink

    def one_is_kept(path, missing_ok=False):
        if path == ours[0]:
            raise PermissionError("in use")
        unlink(path, missing_ok)

    monkeypatch.setattr(pathlib.Path, "unlink", one_is_kept)
    code, said = run([*words, "--yes"], home, environ={"PATH": str(command.parent)}, temporary=shared, rmtree=shutil.rmtree)
    assert code == 0 and not settings.exists() and f"left {ours[0]}, a file of an earlier version that nothing uses: in use" in said
    assert ours[0].exists() and not ours[1].exists() and all(os.path.lexists(path) for path in rest)
    monkeypatch.undo()
    code, said = run([*words, "--yes"], home, temporary=shared)  # nothing else of Fjotur is left
    assert code == 0 and "1 file named" in said and not ours[0].exists()
    assert "nothing of Fjotur is left" in run([*words, "--yes"], home, temporary=shared)[1]


def test_whoever_hands_another_home_never_reaches_this_machines_temporary_folder(tmp_path, monkeypatch):
    """The tests of this command did, once: they are run on machines whose owner uses Fjotur."""
    import tempfile

    shared, ours, _ = a_shared_folder(tmp_path)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(shared))
    home, _, command = made(tmp_path)
    out = io.StringIO()
    assert main(["uninstall", "--purge", "--yes"], environ={"PATH": str(command.parent)}, out=out, system="Darwin", home=home, run_host=lambda words: None) == 0
    assert all(path.exists() for path in ours) and "integer_forward_" not in out.getvalue()
