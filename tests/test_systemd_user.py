"""The host as the user's own systemd service on Linux."""

import subprocess

import pytest

from fjotur.host.service import Job, SystemdUser, manager_for, systemd_quoted, systemd_unit

HOST = Job("fjotur host", "/srv/fj/.venv/bin/python",
           ("-m", "fjotur.host", "run", "--forever", "--settings", "/srv/fj/my settings/host.toml", "--log", "/srv/fj/50%.log"),
           "/srv/fj/src", alone=r"fjotur\.host run")


LOGGED_IN = {"XDG_RUNTIME_DIR": "/run/user/1000"}


class Systemctl:
    """The commands asked, each answered from a table; ``refuse`` makes one fail as the system would."""

    def __init__(self, answers=None, refuse=()):
        self.asked, self.answers, self.refuse = [], answers or {}, refuse

    def __call__(self, words):
        self.asked.append(" ".join(words))
        key = " ".join(words)
        if any(key.startswith(r) for r in self.refuse):
            raise SystemExit(f"{' '.join(words[:2])} failed (1): Access denied")
        for start, answer in self.answers.items():
            if key.startswith(start):
                return answer
        if words[0] == "pgrep":
            raise subprocess.CalledProcessError(1, words)  # none found
        return ""


def test_the_unit_runs_the_host_again_whenever_it_ends_and_starts_with_the_user_s_manager():
    unit = systemd_unit(HOST)
    assert 'ExecStart=/srv/fj/.venv/bin/python -m fjotur.host run --forever --settings "/srv/fj/my settings/host.toml" ' \
           "--log /srv/fj/50%%.log" in unit
    assert "WorkingDirectory=/srv/fj/src\n" in unit and "Restart=always" in unit and "RestartSec=30" in unit
    assert "StartLimitIntervalSec=0" in unit and "WantedBy=default.target" in unit
    assert "Restart=no" in systemd_unit(Job("fjotur tray", "/p", (), "/w", stays=False))
    assert systemd_quoted("$HOME") == "$$HOME" and systemd_quoted('a"b') == '"a\\"b"'


def test_installing_writes_the_unit_enables_it_now_and_has_the_user_linger(tmp_path):
    run = Systemctl({"loginctl show-user": "Linger=no\n"})
    said = SystemdUser(run, tmp_path, "u", LOGGED_IN).install(HOST)
    assert (tmp_path / "fjotur-host.service").read_text() == systemd_unit(HOST)
    assert run.asked[-5:] == ["loginctl show-user u --property=Linger", "loginctl enable-linger u",
                              "systemctl --user show-environment", "systemctl --user daemon-reload",
                              "systemctl --user enable --now fjotur-host.service"]
    assert "WARNING" not in said


def test_a_user_who_may_not_linger_gets_the_host_now_and_is_told_the_line_an_administrator_runs(tmp_path):
    run = Systemctl({"loginctl show-user": "Linger=no\n"}, refuse=["loginctl enable-linger"])
    said = SystemdUser(run, tmp_path, "u", LOGGED_IN).install(HOST)
    assert "systemctl --user enable --now fjotur-host.service" in run.asked
    assert "WARNING" in said and "will not start at boot" in said and "sudo loginctl enable-linger u" in said


def test_a_user_who_lingers_already_is_not_asked_again(tmp_path):
    run = Systemctl({"loginctl show-user": "Linger=yes\n"})
    SystemdUser(run, tmp_path, "u", LOGGED_IN).install(HOST)
    assert not any(a.startswith("loginctl enable-linger") for a in run.asked)


def test_a_host_this_did_not_install_refuses_the_install(tmp_path):
    run = Systemctl({"pgrep": "4242\n"})
    with pytest.raises(SystemExit, match="4242"):
        SystemdUser(run, tmp_path, "u", LOGGED_IN).install(HOST)
    assert not (tmp_path / "fjotur-host.service").exists()


def test_uninstalling_stops_disables_and_removes_the_unit_and_leaves_lingering(tmp_path):
    run = Systemctl({"loginctl show-user": "Linger=yes\n"})
    manager = SystemdUser(run, tmp_path, "u", LOGGED_IN)
    manager.install(HOST)
    run.asked.clear()
    said = manager.uninstall("fjotur host")
    assert run.asked == ["systemctl --user disable --now fjotur-host.service", "systemctl --user daemon-reload"]
    assert not (tmp_path / "fjotur-host.service").exists() and "removed" in said
    assert "removed" not in manager.uninstall("fjotur tray")  # none was installed (no icon on Linux): nothing to say


def test_linux_is_given_the_user_s_systemd():
    assert isinstance(manager_for("Linux", Systemctl()), SystemdUser)
    with pytest.raises(NotImplementedError, match="FreeBSD"):
        manager_for("FreeBSD", Systemctl())


def test_without_a_login_the_user_s_manager_is_found_where_lingering_started_it(tmp_path):
    run = Systemctl({"loginctl show-user": "Linger=no\n"})
    SystemdUser(run, tmp_path, "u", {}, uid=1001).install(HOST)
    assert "env XDG_RUNTIME_DIR=/run/user/1001 systemctl --user enable --now fjotur-host.service" in run.asked
    assert run.asked.index("loginctl enable-linger u") < run.asked.index(
        "env XDG_RUNTIME_DIR=/run/user/1001 systemctl --user show-environment")


def test_with_no_manager_of_the_user_s_own_nothing_is_installed_and_the_administrator_s_line_is_said(tmp_path):
    run = Systemctl({"loginctl show-user": "Linger=no\n"}, refuse=["loginctl enable-linger", "env XDG_RUNTIME_DIR"])
    with pytest.raises(SystemExit) as said:
        SystemdUser(run, tmp_path, "u", {}, uid=1001, sleep=lambda s: None).install(HOST)
    assert "sudo loginctl enable-linger u" in str(said.value) and "Access denied" in str(said.value)
    assert not (tmp_path / "fjotur-host.service").exists()


def test_the_manager_lingering_starts_a_moment_later_is_waited_for(tmp_path):
    class Late(Systemctl):
        tries = 0

        def __call__(self, words):
            if words[-1] == "show-environment":
                Late.tries += 1
                if Late.tries < 3:
                    self.asked.append(" ".join(words))
                    raise SystemExit("Failed to connect to bus: No such file or directory")
            return super().__call__(words)

    run, slept = Late({"loginctl show-user": "Linger=no\n"}), []
    SystemdUser(run, tmp_path, "u", {}, uid=1001, sleep=slept.append).install(HOST)
    assert slept == [1.0, 1.0] and (tmp_path / "fjotur-host.service").exists()
