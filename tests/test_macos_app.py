import hashlib
import plistlib
import subprocess
import sys

import pytest

from fjotur.host import macos_app
from fjotur.host.service import Job, Launchd, launchd_plist

# The program installed is the one built from macos/launcher.c and reviewed with it; a new build changes this.
PROGRAM_SHA256 = "a6cb9fbd55a0e087807c046d982923036b98d11e140f149fafa3f50f324f404c"


def test_the_program_installed_is_the_one_built_from_its_source_for_both_kinds_of_mac():
    data = macos_app.PROGRAM.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PROGRAM_SHA256
    assert data[:4] == bytes.fromhex("cafebabe")  # one file for Apple's chips and Intel's


def test_the_app_is_written_and_signed_as_itself(tmp_path):
    said = []
    inside = macos_app.place(tmp_path / "Fjotur.app", version="1.4.0", run=said.append, icon=tmp_path / "none.icns")
    info = plistlib.loads((tmp_path / "Fjotur.app" / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleIdentifier"] == macos_app.BUNDLE_ID and info["CFBundleExecutable"] == "Fjotur"
    assert "CFBundleIconFile" not in info and info["LSUIElement"] is True
    assert inside.read_bytes() == macos_app.PROGRAM.read_bytes() and inside.stat().st_mode & 0o111
    assert said == [["/usr/bin/codesign", "--force", "--sign", "-", str(tmp_path / "Fjotur.app.new")]]
    assert not (tmp_path / "Fjotur.app.new").exists()


def signed(said):
    def run(words):
        said.append(words)
        (__import__("pathlib").Path(words[-1]) / "Contents" / "_CodeSignature").mkdir()
        return ""
    return run


def test_an_app_already_as_wanted_is_left_as_it_is_and_a_changed_one_is_replaced(tmp_path):
    said = []
    app = tmp_path / "Fjotur.app"
    macos_app.place(app, version="1", run=signed(said), icon=tmp_path / "none.icns")
    before = app.stat().st_ino
    macos_app.place(app, version="1", run=signed(said), icon=tmp_path / "none.icns")
    assert len(said) == 1 and app.stat().st_ino == before  # the host may be starting from it
    macos_app.place(app, version="2", run=signed(said), icon=tmp_path / "none.icns")
    assert len(said) == 2 and plistlib.loads((app / "Contents" / "Info.plist").read_bytes())["CFBundleVersion"] == "2"


def test_an_icon_goes_in_when_there_is_one(tmp_path):
    (tmp_path / "Fjotur.icns").write_bytes(b"icns")
    macos_app.place(tmp_path / "Fjotur.app", version="1", run=lambda w: "", icon=tmp_path / "Fjotur.icns")
    info = plistlib.loads((tmp_path / "Fjotur.app" / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleIconFile"] == "Fjotur"
    assert (tmp_path / "Fjotur.app" / "Contents" / "Resources" / "Fjotur.icns").read_bytes() == b"icns"


def test_a_job_runs_inside_the_app_and_is_counted_as_its():
    plist = plistlib.loads(launchd_plist(Job("fjotur host", "/py", ("-m", "fjotur.host"), "/w"), "/A/Fjotur"))
    assert plist["ProgramArguments"] == ["/A/Fjotur", "/py", "-m", "fjotur.host"]
    assert plist["AssociatedBundleIdentifiers"] == [macos_app.BUNDLE_ID]


def test_the_app_goes_when_neither_the_host_nor_the_icon_is_left(tmp_path):
    def run(words):
        if words[:2] == ["launchctl", "print"]:
            raise SystemExit("not loaded")
        return ""

    agents = Launchd(run, agents=tmp_path / "agents", uid=501, app=tmp_path / "Fjotur.app", version="1")
    agents.install(Job("fjotur host", "/py", (), "/w"))
    agents.install(Job("fjotur tray", "/py", (), "/w", stays=False))
    agents.uninstall("fjotur host")
    assert (tmp_path / "Fjotur.app").exists()
    agents.uninstall("fjotur tray")
    assert not (tmp_path / "Fjotur.app").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="runs the macOS program")
def test_the_program_runs_its_command_and_ends_as_it_ends():
    done = subprocess.run([str(macos_app.PROGRAM), sys.executable, "-c", "raise SystemExit(7)"])
    assert done.returncode == 7
    assert subprocess.run([str(macos_app.PROGRAM), "/no/such/program"], capture_output=True).returncode == 127
