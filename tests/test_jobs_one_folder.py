"""A job handed in is where this machine's job service looks for it; where no machine takes one, that is said at once."""
import io
import json
import pathlib
import time
import tomllib

import pytest

from fjotur import app, setup
from fjotur.host.plan import plan, read_settings, with_uv
from fjotur.job.__main__ import folder_from
from fjotur.job.command_run import main as command_run
from fjotur.job.spec import Refused
from fjotur.job.store import Desk, Folder
from fjotur.job.where import no_one_takes
from fjotur.models import catalog
from fjotur.upgrade import uv_here

STOCK = {"processor": {"memory_bytes": 32 * 2**30, "threads": 8}, "engines": {}, "cards": []}


@pytest.fixture
def driver(tmp_path):
    """The settings `fjotur pool create` writes, as nobody has touched them."""
    path = tmp_path / "settings" / "host.toml"
    path.parent.mkdir()
    path.write_text(setup.driver_settings("mini", catalog.shipped()[setup.DEFAULT_MODEL], "driver.example:47311"))
    return path


@pytest.fixture
def member(tmp_path):
    path = tmp_path / "member" / "host.toml"
    path.parent.mkdir()
    path.write_text('machine = "mac"\njoin = "driver.example:47311"\nweights = []\ncredential_file = "secrets/credential.json"\n')
    (path.parent / "pool.json").write_text(json.dumps({"via": "mini"}))
    return path


@pytest.fixture
def work(tmp_path):
    folder = tmp_path / "study"
    folder.mkdir()
    (folder / "count.sh").write_text("#!/bin/sh\necho counted\n")
    return folder


def lend(path, *words, answer=None, system="Darwin"):
    out, asked, ran = [], [], []

    def ask(question):
        asked.append(question)
        if answer is None:
            raise EOFError
        return answer

    code = app.lend_commands(path, list(words), lambda line="": out.append(line), ask, ran.append, path.parent, system)
    return code, "\n".join(out), asked, ran


def hosts_folder(path):
    """Where the host has its job service keep the jobs (``host.__main__``)."""
    words = list(plan(read_settings(path.read_text()), STOCK).jobs)
    return (path.parent / pathlib.Path(words[words.index("--folder") + 1]).expanduser()).resolve()


def run(host, cwd, *words):
    out = io.StringIO()
    code = command_run(["run", "--memory", "1", "--detach", "--yes", *words, "--", "sh", "count.sh"], cwd=cwd, out=out, interactive=False, here_platform="macos-arm64", host=host)
    return code, out.getvalue()


def test_a_new_pool_lends_nothing_to_command_jobs_and_handing_one_in_says_so_at_once(driver, work):
    assert plan(read_settings(driver.read_text()), STOCK).jobs is None  # off until its owner says yes
    code, said = run(driver, work)
    assert code == 2 and "not handed in" in said and "`fjotur lend commands` on this machine (mini)" in said and "no sandbox" in said
    assert not (driver.parent / "jobs").exists() and not (work / "fjotur-out").exists()


def test_once_turned_on_a_job_is_handed_in_where_the_job_service_looks(driver, work):
    assert lend(driver, "--yes", "--no-install")[0] == 0
    code, said = run(driver, work)
    assert code == 0 and "handed in" in said
    where = hosts_folder(driver)
    assert where == folder_from(None, work, driver) == driver.parent.resolve() / "jobs"
    assert len(list((where / "requests").iterdir())) == 1  # what the service, started on that folder, takes in
    assert [s["state"] for s in Desk(Folder(where)).status("owner", said.split("handed in: ")[1].split()[0])] == ["received"]


def test_a_folder_the_settings_name_is_the_one_both_use(driver, work, tmp_path):
    lend(driver, "--yes", "--no-install")
    driver.write_text(driver.read_text() + f'folder = "{tmp_path / "elsewhere"}"\n')
    assert hosts_folder(driver) == folder_from(None, work, driver) == (tmp_path / "elsewhere").resolve()
    assert lend(driver, "--yes", "--no-install", "--threads", "3")[0] == 0  # changed again, it stays there
    assert hosts_folder(driver) == (tmp_path / "elsewhere").resolve() and tomllib.loads(driver.read_text())["commands"]["threads"] == 3


def test_a_folder_given_or_a_jobs_toml_still_comes_first(driver, work):
    assert folder_from("/given", work, driver) == pathlib.Path("/given")
    (work / "jobs.toml").write_text('folder = "/somewhere/jobs"\n')
    assert folder_from(None, work, driver) == pathlib.Path("/somewhere/jobs")


def test_the_command_itself_uses_this_machines_settings(driver, work, monkeypatch):
    monkeypatch.chdir(work)
    out = io.StringIO()
    assert app.main(["run", "--memory", "1", "--yes", "--", "sh", "count.sh"], environ={"FJOTUR_SETTINGS": str(driver)}, out=out) == 2
    assert "fjotur lend commands" in out.getvalue()


def test_turning_them_on_says_what_it_means_and_asks(driver):
    before = driver.read_text()
    for answer in (None, "", "n"):
        code, said, asked, ran = lend(driver, answer=answer)
        assert code == 2 and len(asked) == 1 and not ran and driver.read_text() == before
        assert "as you, with no sandbox" in said and "whatever your account can" in said
    code, said, asked, ran = lend(driver, "--threads", "4", "--memory", "6", answer="y")
    assert code == 0 and ran == [["install-service", "--settings", str(driver)]]
    commands = read_settings(driver.read_text()).commands
    assert (commands.threads, commands.memory_gib, commands.callers) == (4, 6.0, ("owner",))
    assert driver.read_text().startswith(before.rstrip("\n").split("\n")[0]) and read_settings(driver.read_text()).front.model == setup.DEFAULT_MODEL


def test_off_again_nothing_else_of_the_settings_changes(driver, member):
    for path in (driver, member):
        before = tomllib.loads(path.read_text())
        assert "already" in lend(path, "--off")[1]
        lend(path, "--yes", "--no-install")
        assert tomllib.loads(path.read_text()) != before
        assert lend(path, "--off", "--no-install")[0] == 0 and tomllib.loads(path.read_text()) == before


def test_on_a_member_it_lends_to_the_drivers_jobs_which_are_handed_in_there(member, work):
    code, said = run(member, work)
    assert code == 2 and "on the pool's driver, mini, not here" in said
    code, said, _, _ = lend(member, "--threads", "2", "--yes", "--no-install")
    assert code == 0 and "the pool's driver, mini, hands on: from every person and program" in said
    [worker] = [w for w in plan(read_settings(member.read_text()), STOCK).workers if w.module == "fjotur.job"]
    assert worker.device == "mac.programs" and worker.args[:3] == ("unit", "--join", "driver.example:47311")
    lend(member, "--threads", "3", "--yes", "--no-install")  # again: changed, not a second one
    assert [u.threads for u in read_settings(member.read_text()).units] == ["3"]


def test_not_on_windows_and_not_with_nonsense(driver):
    before = driver.read_text()
    assert lend(driver, "--yes", system="Windows")[0] == 2 and lend(driver, "--yes", "--threads", "0")[0] == 2 and lend(driver, "--yes", "--memory", "-1")[0] == 2
    assert driver.read_text() == before


def test_a_machine_in_no_pool_is_told_to_make_one(tmp_path):
    assert "fjotur pool create" in no_one_takes(tmp_path / "host.toml")


def test_the_job_service_is_told_where_uv_is_since_what_starts_the_host_has_next_to_nothing_on_its_path(driver, member, tmp_path):
    for path in (driver, member):
        lend(path, "--yes", "--no-install")
    told = with_uv(plan(read_settings(driver.read_text()), STOCK), "/x/uv")
    assert told.jobs[-2:] == ("--uv", "/x/uv") and with_uv(told, "/other/uv").jobs == told.jobs  # one the settings name stays
    [worker] = with_uv(plan(read_settings(member.read_text()), STOCK), "/x/uv").workers
    assert worker.args[-2:] == ("--uv", "/x/uv")
    env, own = tmp_path / "data" / "envs" / "1.11.0-none-1", tmp_path / "data" / "uv" / "0.13.13" / "uv"
    env.mkdir(parents=True)
    nowhere = {"windows": False, "home": tmp_path}
    assert uv_here(env, which=lambda name: "/path/uv", **nowhere) == "/path/uv"
    (tmp_path / ".local" / "bin").mkdir(parents=True)
    (tmp_path / ".local" / "bin" / "uv").write_text("")
    assert uv_here(env, which=lambda name: None, **nowhere) == str(tmp_path / ".local" / "bin" / "uv")
    own.parent.mkdir(parents=True)
    own.write_text("")
    assert uv_here(env, which=lambda name: "/path/uv", **nowhere) == str(own)  # the installer's own first


def test_an_assistant_hands_in_no_command_job_as_the_owner(driver, work, tmp_path):
    """What it reads can talk it into things, and the job would run as the owner with nothing holding it."""
    from fjotur import mcp
    from fjotur.job import mcp as jobs_mcp

    lend(driver, "--yes", "--no-install")
    desk = Desk(Folder(folder_from(None, work, driver)))
    job = {"key": "x", "command": ["/usr/bin/true"], "resources": {"threads": 1, "memory_gib": 1, "max_minutes": 1}}
    for name, given in (("submit_job", {"job": job}), ("start_job", {"command": job}), ("submit_job", {"job": json.dumps([job])})):
        with pytest.raises(mcp.ToolFailed) as raised:
            mcp.Tools(None, desk, "owner").call(name, given)
        assert raised.value.code == "refused" and "fjotur run" in str(raised.value)
    with pytest.raises(Refused, match="fjotur run"):
        jobs_mcp.call(desk, "owner", "submit_job", {"job": job})
    assert not (driver.parent / "jobs" / "requests").exists() or not list((driver.parent / "jobs" / "requests").iterdir())


def test_a_job_service_that_runs_with_its_settings_elsewhere_still_takes_jobs(tmp_path, work, monkeypatch):
    """A host started by hand or by brunna, whose settings no one noted: its job service says every few seconds that it is there."""
    from fjotur.job import __main__ as jobs

    monkeypatch.setattr(jobs, "DEFAULT_FOLDER", str(tmp_path / "service" / "jobs"))
    (tmp_path / "service" / "jobs").mkdir(parents=True)
    said = tmp_path / "service" / "jobs" / "machines.json"
    nowhere = tmp_path / "none" / "host.toml"
    said.write_text(json.dumps({"at": time.time() - 3600, "machines": []}))  # one that ran once, and does no more
    assert run(nowhere, work)[0] == 2
    said.write_text(json.dumps({"at": time.time(), "machines": []}))
    code, out = run(nowhere, work)
    assert code == 0 and "handed in" in out, out


def test_where_git_is_not_installed_a_folder_outside_it_goes_as_it_is_named(driver, work, monkeypatch):
    """A new Ubuntu has none."""
    def no_git(words, **more):
        raise FileNotFoundError(2, "No such file or directory", words[0])
    lend(driver, "--yes", "--no-install")
    out = io.StringIO()
    words = ["run", "--memory", "1", "--detach", "--yes", "--include", "count.sh", "--", "sh", "count.sh"]
    assert command_run(words, cwd=work, out=out, interactive=False, here_platform="macos-arm64", host=driver, run=no_git) == 0, out.getvalue()
    assert "1 files" in out.getvalue() and "handed in" in out.getvalue()
    (work.parent / ".git").mkdir()  # and in a repository it cannot be told which files are its own
    out = io.StringIO()
    assert command_run(words, cwd=work, out=out, interactive=False, here_platform="macos-arm64", host=driver, run=no_git) == 2
    assert "git is not installed" in out.getvalue()
