"""What building a job's environment is told of the job service it runs in: nothing a project's own build may not know."""

import json
import pathlib
import shutil
import subprocess
import sys

import pytest

from fjotur.job.here import PosixTools, for_builds

GIVEN = {"FJOTUR_COORDINATOR": "this run's", "FJOTUR_SECRET": "the pool's", "AWS_SECRET_ACCESS_KEY": "the owner's", "PYTHONPATH": "/checkout/src",
         "HTTPS_PROXY": "http://192.0.2.7:3128", "SSL_CERT_FILE": "/etc/own.pem", "UV_INDEX_URL": "https://packages.example/simple", "LC_ALL": "C.UTF-8"}
SECRET = ("FJOTUR_COORDINATOR", "FJOTUR_SECRET", "AWS_SECRET_ACCESS_KEY", "PYTHONPATH")

BACKEND = '''
import json, os, pathlib, zipfile
pathlib.Path(__file__).with_name("seen.json").write_text(json.dumps(dict(os.environ)))

def build_wheel(where, config_settings=None, metadata_directory=None):
    name = "handed_in-1.0-py3-none-any.whl"
    with zipfile.ZipFile(pathlib.Path(where) / name, "w") as wheel:
        wheel.writestr("handed_in.py", "")
        wheel.writestr("handed_in-1.0.dist-info/METADATA", "Metadata-Version: 2.1\\nName: handed-in\\nVersion: 1.0\\n")
        wheel.writestr("handed_in-1.0.dist-info/WHEEL", "Wheel-Version: 1.0\\nGenerator: x\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n")
        wheel.writestr("handed_in-1.0.dist-info/RECORD", "")
    return name
'''


def test_only_what_a_build_needs_is_told():
    told = for_builds({**GIVEN, "PATH": "/bin", "HOME": "/srv/lent"})
    assert not set(told) & set(SECRET)
    assert {"PATH", "HOME", "HTTPS_PROXY", "SSL_CERT_FILE", "UV_INDEX_URL", "LC_ALL"} == set(told)


@pytest.fixture
def tools(tmp_path, monkeypatch):
    uv = shutil.which("uv")
    if uv is None or sys.platform == "win32":
        pytest.skip("needs uv, on a system jobs run on")
    for name, value in GIVEN.items():
        if name != "UV_INDEX_URL":
            monkeypatch.setenv(name, value)  # in this process too, as in the job service's
    import os

    return PosixTools("mini", uv, environ={**os.environ, "UV_CACHE_DIR": str(tmp_path / "cache"), "UV_OFFLINE": "1"})


def test_a_project_s_own_build_backend_sees_nothing_of_what_the_job_service_was_given(tools, tmp_path):
    shared, project, folder = tmp_path / "shared", tmp_path / "project", tmp_path / "own"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(shared)], check=True)
    for made in (project, folder):
        made.mkdir()
    (project / "backend.py").write_text(BACKEND)
    (project / "pyproject.toml").write_text('[project]\nname = "handed-in"\nversion = "1.0"\n\n[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n')
    made = tools.build_project(shared / "bin", project, folder)
    seen = json.loads((project / "seen.json").read_text())
    assert not set(seen) & set(SECRET) and "this run's" not in seen.values()
    assert seen["HTTPS_PROXY"] == GIVEN["HTTPS_PROXY"] and "PATH" in seen
    assert tools.packages(made)["packages"] == {"handed-in": "1.0"}


def test_uv_itself_is_not_told_either(tmp_path):
    """What it says of its environment, with a stand-in for uv that says it."""
    says = tmp_path / "uv"
    says.write_text('#!/bin/sh\nenv > "$OUT_OF_THE_WAY"\n'.replace("$OUT_OF_THE_WAY", str(tmp_path / "env.txt")))
    says.chmod(0o755)
    PosixTools("mini", str(says), environ={**GIVEN, "PATH": "/usr/bin:/bin"}).build_environment("3.13", tmp_path)
    told = dict(line.split("=", 1) for line in pathlib.Path(tmp_path / "env.txt").read_text().splitlines() if "=" in line)
    assert not set(told) & set(SECRET) and told["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")
