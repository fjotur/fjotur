import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import uuid

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("release", ROOT / "install" / "release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


@pytest.fixture(autouse=True)
def lists_written_elsewhere(monkeypatch):
    """The lists are uv's to write (tested where they are made); here only the installers are looked at."""
    monkeypatch.setattr(release, "write_lists", lambda project, out: [])


def version():
    import tomllib

    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def test_each_published_installer_installs_that_release_s_wheel_and_nothing_else_changes(tmp_path):
    v = version()
    release.main(["--tag", f"v{v}", "--out", str(tmp_path)])
    wheel = f"https://github.com/fjotur/fjotur/releases/download/v{v}/fjotur-{v}-py3-none-any.whl"
    for name in ("install.sh", "install.ps1"):
        original = (ROOT / "install" / name).read_text(encoding="utf-8").splitlines()
        written = (tmp_path / name).read_text(encoding="utf-8").splitlines()
        changed = [(a, b) for a, b in zip(original, written) if a != b]
        assert len(original) == len(written) and len(changed) == 3  # what to install, its release, and the checker
        source, tag, checker = (b for a, b in changed)
        assert wheel in source and '"fjotur"' not in source and "fjotur}" not in source
        assert f"v{v}" in tag
        assert len(checker) > 10_000 and checker.count("'") == 2


def test_the_shell_installer_still_lets_the_environment_choose(tmp_path):
    release.main(["--tag", f"v{version()}", "--out", str(tmp_path)])
    line = next(l for l in (tmp_path / "install.sh").read_text().splitlines() if l.startswith("FJOTUR_SOURCE="))
    run = lambda env: subprocess.run(["sh", "-c", f'{line}\necho "$FJOTUR_SOURCE"'], env=env, capture_output=True,
                                     text=True, check=True).stdout.strip()
    assert run({}).endswith(f"fjotur-{version()}-py3-none-any.whl")
    assert run({"FJOTUR_SOURCE": "/tmp/mine.whl"}) == "/tmp/mine.whl"


def test_the_shell_installer_unpublished_and_not_told_installs_nothing(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    done = subprocess.run(["sh", str(ROOT / "install" / "install.sh")], env=env, capture_output=True, text=True)
    assert done.returncode == 1 and "does not say what to install" in done.stderr and "releases/latest" in done.stderr
    assert not any(tmp_path.iterdir())  # nothing downloaded, nothing written


def test_a_tag_that_is_not_the_version_writes_nothing(tmp_path):
    with pytest.raises(SystemExit, match="not v"):
        release.main(["--tag", "v0.0.1", "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_an_installer_whose_default_line_moved_is_refused():
    with pytest.raises(SystemExit, match="exactly once"):
        release.published("install.sh", 'FJOTUR_SOURCE="fjotur"\n', {"SOURCE": "https://x/w.whl"})


def test_the_checker_an_installer_carries_is_the_same_bytes_each_time_it_is_made():
    package = ROOT / "src" / "fjotur"
    assert release.checker(package) == release.checker(package)


def test_the_unpublished_installers_check_nothing_and_say_no_release():
    sh = (ROOT / "install" / "install.sh").read_text()
    assert 'FJOTUR_RELEASE="${FJOTUR_RELEASE-}"' in sh and "FJOTUR_CHECKER=''" in sh
    assert "astral.sh/uv/install" not in sh and "astral.sh/uv/install" not in (ROOT / "install" / "install.ps1").read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="the shell installer is for macOS and Linux")
@pytest.mark.parametrize("system, tools, quiet", [("Darwin", False, True), ("Darwin", True, False), ("Linux", False, False)])
def test_a_mac_without_the_developer_tools_is_not_asked_to_install_them(tmp_path, system, tools, quiet):
    text = (ROOT / "install" / "install.sh").read_text(encoding="utf-8")
    part = text[text.index('  QUIET=""\n'):text.index('  PYTHON="$(')]
    commands = {"uname": f"echo {system}", "xcode-select": f"exit {0 if tools else 2}", "install_name_tool": "echo asked",
                "uv": 'install_name_tool -id here there; echo "$@"'}
    (tmp_path / "bin").mkdir()
    (tmp_path / "work").mkdir()
    for name, does in commands.items():
        (tmp_path / "bin" / name).write_text(f"#!/bin/sh\n{does}\n")
        (tmp_path / "bin" / name).chmod(0o755)
    done = subprocess.run(["sh", "-eu", "-c", part + '\ninstall_name_tool'], capture_output=True, text=True, check=True, env={
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "UV": str(tmp_path / "bin" / "uv"), "WORK": str(tmp_path / "work"), "PYTHON_VERSION": "3.13"})
    asked = [] if quiet else ["asked"]
    assert done.stdout.split("\n")[:-1] == [*asked, "python install --managed-python 3.13", "asked"]  # and only for that one command


POLICY = '"HKLM:\\SYSTEM\\CurrentControlSet\\Control\\CI\\Policy"'
BUILD = "[Environment]::OSVersion.Version.Build"


def smart_app_control():
    """The part of the Windows installer that looks at Smart App Control, and what stands before and after it."""
    text = (ROOT / "install" / "install.ps1").read_text(encoding="utf-8")
    begins, ends = text.index("# Smart App Control"), text.index("# uv (it installs Python")
    return text[:begins], text[begins:ends], text[ends:]


def test_the_windows_installer_looks_at_smart_app_control_before_it_downloads_or_writes_anything():
    before, part, after = smart_app_control()
    does = re.compile(r"Invoke-|New-Item|Move-Item|Remove-Item|Expand-Archive|WriteAllBytes|Set-|Out-File|Start-Process|Add-|& ")
    code = lambda text: "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    assert not does.search(code(before)) and not does.search(code(part)) and does.search(after)
    # Read, in one place, and named once: nothing in the whole installer changes it or asks to be run as an administrator.
    whole = before + part + after
    assert whole.count(POLICY) == 1 and whole.count("VerifiedAndReputablePolicyState") == 2 and whole.count("HKLM:") == 1
    assert "RunAs" not in whole
    # The pause stands after its note, and is in this part: so before all that is downloaded and written.
    assert part.index("It goes on in 15 seconds") < part.index("Start-Sleep -Seconds 15") < part.index('"evaluation" {')
    assert part.count("throw ") == 1 and part.count("Start-Sleep") == 1


def in_powershell(build, state, installed):
    """The part by itself, as a script: on a Windows of this build, with this value (PowerShell's; None: none there), over
    an earlier Fjotur or not. The value is in a key of the user's own, which is taken away again; the pause is only said."""
    _, part, _ = smart_app_control()
    key = f"HKCU:\\Software\\fjotur-test-{uuid.uuid4()}"
    assert part.count(POLICY) == 1 and part.count(BUILD) == 1
    part = part.replace(POLICY, f'"{key}"').replace(BUILD, str(build))
    value = "" if state is None else f'New-ItemProperty -Path "{key}" -Name VerifiedAndReputablePolicyState {state} | Out-Null\n'
    return f"""$ErrorActionPreference = "Stop"
$env:LOCALAPPDATA = Join-Path ([IO.Path]::GetTempPath()) "fjotur-test-{uuid.uuid4()}"
New-Item -ItemType Directory -Path (Join-Path $env:LOCALAPPDATA "{'fjotur' + chr(92) + 'envs' if installed else 'other'}") | Out-Null
New-Item -Path "{key}" | Out-Null
{value}function Start-Sleep($Seconds) {{ Write-Host "waits $Seconds" }}
$repository = "https://github.com/fjotur/fjotur"
try {{
{part}
Write-Host "goes on"
}} catch {{ Write-Host "stops: $_" }} finally {{
$key, $folder = "{key}", $env:LOCALAPPDATA   # taken away only where they are the two made above, whatever is moved here later
if ($key -like "HKCU:\\Software\\fjotur-test-*") {{ Remove-Item -LiteralPath $key }}
if ((Split-Path -Leaf $folder) -like "fjotur-test-*" -and $folder.StartsWith([IO.Path]::GetTempPath())) {{ Remove-Item -Recurse -LiteralPath $folder }}
}}
"""


WINDOWS_CASES = {  # the build, the value, whether Fjotur is there -> what is said first, whether it waits, whether it goes on
    "on, new": (26100, "-PropertyType DWord -Value 1", False, "stops: not installed: Smart App Control is on", False, False),
    "on, over an earlier one": (26100, "-PropertyType DWord -Value 1", True, "note: Smart App Control is on", True, True),
    "evaluation": (22000, "-PropertyType DWord -Value 2", False, "note: Smart App Control is in evaluation", False, True),
    "off": (26100, "-PropertyType DWord -Value 0", False, "goes on", False, True),
    "no value": (26100, None, False, "note: the installer could not see", False, True),
    "a number not known": (26100, "-PropertyType DWord -Value 3", False, "note: the installer could not see", False, True),
    "not a number": (26100, "-PropertyType String -Value 1", False, "note: the installer could not see", False, True),
    "Windows 10": (21999, "-PropertyType DWord -Value 1", False, "goes on", False, True),
}


@pytest.mark.skipif(sys.platform != "win32", reason="run by Windows PowerShell")
@pytest.mark.parametrize("case", WINDOWS_CASES)
def test_what_the_windows_installer_does_about_smart_app_control(tmp_path, case):
    build, state, installed, first, waits, goes_on = WINDOWS_CASES[case]
    script = tmp_path / "part.ps1"
    script.write_text(in_powershell(build, state, installed), encoding="ascii")
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                          capture_output=True, text=True, timeout=120, env=dict(os.environ))
    said = done.stdout.strip()
    assert done.returncode == 0 and said.startswith(first), done.stdout + done.stderr
    assert ("waits 15" in said) == waits and said.endswith("goes on") == goes_on
