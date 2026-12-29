import io
import json
import pathlib
import ssl

import pytest

from fjotur import snapshot
from fjotur.app import LEFT, config_folder, main, settings_path
from fjotur.host.supervise import Supervisor


class FakeProcess:
    def __init__(self, lines=()):
        self.stdin, self.stdout, self.code, self.pid = io.StringIO(), iter(lines), None, 4242

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


NOTHING_TO_LEND = {"processor": {"system": "Darwin", "memory_bytes": 0}, "cards": [], "engines": []}
A_MAC = {"processor": {"system": "Darwin", "memory_bytes": 16 * 2**30}, "cards": [],
         "engines": [{"engine": "whole-cpu", "usable": True, "reason": "ok"}]}


def run(argv, tmp, **more):
    out = io.StringIO()
    more.setdefault("stock", lambda: NOTHING_TO_LEND)  # never this machine's own
    more.setdefault("memory_now", lambda: None)  # nor its memory: how much it lends now is not known
    more.setdefault("port_free", lambda port: True)  # nor its ports, where a pool may run
    more.setdefault("listening", lambda port: False)
    more.setdefault("page_answers", lambda port: False)  # nor a page of its own
    code = main(argv, environ={}, out=out, system="Darwin", home=tmp, run_host=more.pop("run_host", lambda words: None), **more)
    return code, out.getvalue()


def test_settings_are_found_where_install_noted_them(tmp_path):
    folder = config_folder("Darwin", {}, tmp_path)
    assert folder == tmp_path / "Library" / "Application Support" / "fjotur"
    assert config_folder("Windows", {"APPDATA": "C:/Users/x/AppData/Roaming"}, tmp_path) == pathlib.Path("C:/Users/x/AppData/Roaming/fjotur")
    assert config_folder("Linux", {}, tmp_path) == tmp_path / ".config" / "fjotur"
    assert settings_path(None, {}, folder) == folder / "host.toml"
    elsewhere = tmp_path / "dev" / "host-pc.toml"
    calls = []
    run(["install", "--settings", str(elsewhere)], tmp_path, run_host=calls.append)
    assert calls == [["install-service", "--settings", str(elsewhere.resolve())]]
    assert settings_path(None, {}, folder) == elsewhere.resolve()  # every later hc finds them
    assert settings_path(None, {"FJOTUR_SETTINGS": "/x.toml"}, folder) == pathlib.Path("/x.toml")


def test_status_shows_now_and_a_stale_state_as_the_last_known(tmp_path):
    settings = tmp_path / "host.toml"
    sup = Supervisor({"pc.card": ["a"]}, lambda c: FakeProcess(["loaded"]), lambda line: None, clock=lambda: 100.0)
    sup.step()
    sup.hold(["pc.card"], "the owner is using this machine (input 5 s ago)")
    snapshot.write(tmp_path / "status.json", {"machine": "pc", "join": "100.0.0.1:47311", "driver": False, "takes_jobs": False,
                                              "paused": False, "yielding": {"held": True, "why": "the owner is using this machine (input 5 s ago)"},
                                              "lent": {"pc.card": {"engine": "whole", "device": "cuda", "memory_gib": 10, "threads": None}},
                                              "refused": {"cpu": "with the units before it, lends more of the machine's memory than its 16.0 GiB"},
                                              "processes": sup.snapshot()}, clock=lambda: 1000.0)
    _, now = run(["status", "--settings", str(settings)], tmp_path, clock=lambda: 1003.0)
    assert "pc: lends to the pool; joins 100.0.0.1:47311 (as of 3 s ago)" in now
    assert "stepping aside: the owner is using this machine" in now  # this machine's owner sees why; the pool does not
    assert "pc.card (whole on the cuda, 10 GiB): held" in now and "pc.cpu: cannot run here" in now
    assert "last said" not in now  # its stopping when held is not a failure: why it is held is said above
    _, later = run(["status", "--settings", str(settings)], tmp_path, clock=lambda: 1000.0 + 600)
    assert "LAST KNOWN, 10 min ago: the host is not running" in later
    _, nothing = run(["status", "--settings", str(tmp_path / "none" / "host.toml")], tmp_path)
    assert "no host has run" in nothing
    # Installed, and no pool made yet: the host keeps no state then, and its page is up.
    _, no_pool = run(["status", "--settings", str(tmp_path / "none" / "host.toml")], tmp_path, page_answers=lambda port: port == 47315)
    assert no_pool.startswith("Fjotur runs, and this machine is in no pool yet") and "`fjotur open`" in no_pool and "`fjotur join`" in no_pool
    (tmp_path / "left").mkdir()
    (tmp_path / "left" / LEFT).write_text("")
    assert "left its pool" in run(["status", "--settings", str(tmp_path / "left" / "host.toml")], tmp_path, page_answers=lambda port: True)[1]


def test_the_pool_view_is_the_drivers_and_says_so_elsewhere(tmp_path):
    settings = tmp_path / "host.toml"
    snapshot.write(tmp_path / "status.json", {"machine": "mbp", "join": "100.0.0.1:47311", "driver": False}, clock=lambda: 1.0)
    _, elsewhere = run(["pool", "--settings", str(settings)], tmp_path, clock=lambda: 2.0)
    assert "kept on its driver" in elsewhere and "100.0.0.1:47311" in elsewhere
    snapshot.write(tmp_path / "status.json", {"machine": "mini", "join": "127.0.0.1:47311", "driver": True, "takes_jobs": True}, clock=lambda: 1.0)
    snapshot.write(tmp_path / "pool.json", {"devices": {"pc.card": {"machine": "pc"}, "mbp.cpu": {"machine": "mbp"}},
                                            "models": {"Qwen/Qwen2.5-1.5B-Instruct": {"layout": "28 layers on pc.card; helpers ['mbp.cpu']"}}},
                   clock=lambda: 1.0)
    (tmp_path / "jobs" / "jobs" / "owner" / "k").mkdir(parents=True)
    (tmp_path / "jobs" / "jobs" / "owner" / "k" / "state.json").write_text(json.dumps({"state": "done"}))
    _, there = run(["pool", "--settings", str(settings)], tmp_path, clock=lambda: 3.0)
    assert "2 units here" in there and "pc.card (machine pc)" in there and "28 layers on pc.card" in there and "1 done" in there


def test_logs_endpoint_and_jobs_go_through_the_one_command(tmp_path):
    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mini"\nkey_file = "secrets/key"\n[front]\nmodel = "m"\nlayers = 2\nmeet_port = 1\nhttp_port = 47312\n')
    (tmp_path / "host.log").write_text("STARTED front\n[front] READY 47312\n[jobs] JOB owner/k DONE\n")
    _, logs = run(["logs", "jobs", "--settings", str(settings)], tmp_path)
    assert logs.strip() == "[jobs] JOB owner/k DONE"
    # (a host writes the time before every line: a unit's lines are found behind it, and shown with it)
    (tmp_path / "host.log").write_text("2026-12-22 09:07:01 STARTED front\n2026-12-22 09:07:02 [front] READY 47312\n[jobs] JOB owner/old DONE\n"
                                       "2026-12-22 09:07:03 [jobs] JOB owner/k DONE\n2026-12-22 09:07:04 RESTARTING jobs: it ended\n")
    _, logs = run(["logs", "jobs", "--settings", str(settings)], tmp_path)
    assert logs.splitlines() == ["[jobs] JOB owner/old DONE", "2026-12-22 09:07:03 [jobs] JOB owner/k DONE", "2026-12-22 09:07:04 RESTARTING jobs: it ended"]
    _, endpoint = run(["endpoint", "--settings", str(settings)], tmp_path)
    assert "http://127.0.0.1:47312/v1" in endpoint and str(tmp_path / "secrets" / "key") in endpoint and "models: m" in endpoint
    seen = []
    code, _ = run(["jobs", "status", "k", "--folder", "/f"], tmp_path, run_jobs=lambda words, environ, out: seen.append(words) or 0)
    assert code == 0 and seen == [["status", "k", "--folder", "/f"]]


def test_the_supervisors_snapshot_says_each_process_as_it_is_now():
    times = iter([10.0, 10.0, 25.0, 25.0])
    sup = Supervisor({"a": ["x"]}, lambda c: FakeProcess(["hello", "ready"]), lambda line: None, clock=lambda: next(times))
    sup.step()
    import time as _t
    _t.sleep(0.05)  # the lines are passed on in a thread of their own
    state = sup.snapshot()["a"]
    assert state["state"] == "running" and state["running_s"] == 15.0 and state["starts"] == 1 and state["last"] == ["hello", "ready"]


class HostWaits(Exception):
    pass


def started_host(settings, installs):
    """``run_host`` as installing the service starts the host: it trades the invite `fjotur join` kept, as it starts."""
    from fjotur import joining

    def waits(seconds):
        raise HostWaits  # refused: a real host would wait for another invite

    def host(words):
        installs.append(words)
        try:
            joining.until_joined(settings.resolve(), lambda line: None, sleep=waits)
        except HostWaits:
            pass

    return host


def test_a_pool_is_made_a_machine_invited_and_joined_and_it_leaves(tmp_path):
    import re

    from fjotur.host.plan import read_settings
    from fjotur.members import Members
    from fjotur.transport import MeetingPoint

    driver = tmp_path / "mini" / "host.toml"
    driver.parent.mkdir()
    driver.write_text('machine = "mini"\nkey_file = "secrets/key"\n[front]\nmodel = "m"\nlayers = 2\nmeet_port = 1\nhttp_port = 2\n')
    point = MeetingPoint(None, members=Members(driver.parent / "secrets" / "pool"))
    try:
        at = f"127.0.0.1:{point.address[1]}"
        code, said = run(["pool", "create", "--address", at, "--settings", str(driver)], tmp_path)
        assert code == 0 and read_settings(driver.read_text()).pool.address == at
        code, said = run(["invite", "mbp", "--settings", str(driver)], tmp_path)
        text = re.search(r"^  (fj1\.\S+)$", said, re.M).group(1)
        joiner = tmp_path / "mbp" / "host.toml"
        installs = []
        host = started_host(joiner, installs)
        code, said = run(["join", "--no-wait", "--settings", str(joiner)], tmp_path / "mbphome", run_host=host,
                         ask=lambda prompt: text if "invite" in prompt else "")  # pasted where it asks, not on the command line
        assert code == 0 and "joined pool" in said and installs == [["install-service", "--settings", str(joiner.resolve())]]
        joined = read_settings(joiner.read_text())
        assert (joined.machine, joined.join, joined.credential_file) == ("mbp", at, "secrets/credential.json")
        assert (joiner.parent / "secrets" / "credential.json").stat().st_mode & 0o777 == 0o600
        assert not (joiner.parent / "secrets" / "invite.json").exists()  # traded, then gone
        before = (joiner.read_text(), (joiner.parent / "secrets" / "credential.json").read_text())
        code, said = run(["join", text, "--no-wait", "--settings", str(joiner)], tmp_path, run_host=started_host(joiner, []))
        assert code == 0 and "took this invite already" in said  # traded once, and it is in the pool by it
        assert (joiner.read_text(), (joiner.parent / "secrets" / "credential.json").read_text()) == before  # still in its pool
        code, said = run(["leave", "--no-uninstall", "--settings", str(joiner)], tmp_path)
        assert "mbp left the pool" in said and (driver.parent / "secrets" / "pool" / "revoked" / "mbp").exists()
        run(["pool", "remove", "pc", "--settings", str(driver)], tmp_path)
        assert (driver.parent / "secrets" / "pool" / "revoked" / "pc").exists()
    finally:
        point.close()


def test_hosts_pass_the_credential_and_the_drivers_members_on():
    from fjotur.host.plan import plan, read_settings

    stock = {"processor": {"system": "Darwin", "memory_bytes": 64 * 2**30}, "cards": [],
             "engines": [{"engine": "whole-cpu", "usable": True, "reason": "ok"}]}
    unit = read_settings('machine = "mbp"\njoin = "h:1"\nweights = ["w"]\nwhole_models = "m"\ncredential_file = "/c.json"\n'
                         '[[unit]]\nname = "cpu"\nengine = "whole"\n')
    assert ("--credential-file", "/c.json") == tuple(plan(unit, stock).workers[0].args[-4:-2]) or "--credential-file" in plan(unit, stock).workers[0].args
    driver = read_settings('machine = "mini"\n[front]\nmodel = "m"\nlayers = 2\nmeet_port = 1\nhttp_port = 2\n'
                           '[pool]\nfolder = "/p"\naddress = "h:1"\n')
    assert plan(driver, stock).front[-3:] == ("--members", "/p", "--accept-shared-secret")


class Reach:
    def __init__(self, problems=(), refuse=None):
        self._problems, self._refuse, self.opened_ports = list(problems), refuse, []

    def problems(self):
        return self._problems

    def address(self):
        return "100.64.0.7"

    def open(self, port):
        if self._refuse:
            raise RuntimeError(self._refuse)
        self.opened_ports.append(port)


def test_a_pool_is_made_from_nothing_and_its_driver_lends_what_its_owner_says_yes_to(tmp_path):
    from fjotur.host.plan import plan, read_settings

    settings = tmp_path / "conf" / "host.toml"
    settings.parent.mkdir()
    code, said = run(["pool", "create", "--settings", str(settings)], tmp_path, reach=Reach(["Tailscale is not logged in: open it and log in"]))
    assert code == 2 and "not yet: Tailscale is not logged in" in said and not settings.exists()
    code, said = run(["pool", "create", "--settings", str(settings)], tmp_path, reach=Reach(refuse="serve is not enabled"))
    assert code == 2 and "serve is not enabled" in said and not settings.exists()
    reach, installs, asked = Reach(), [], []
    code, said = run(["pool", "create", "--no-wait", "--settings", str(settings)], tmp_path, reach=reach, stock=lambda: A_MAC,
                     run_host=installs.append, ask=lambda prompt: asked.append(prompt) or "", node="Someones-MacBook-Pro.local")
    assert code == 0 and reach.opened_ports == [47311] and asked == ["lend these? [Y/n] "]
    made = read_settings(settings.read_text())
    assert made.machine == "someones-macbook-pro" and made.front.model == "Qwen/Qwen2.5-0.5B-Instruct" and made.front.layers == 24
    assert made.pool.address == "100.64.0.7:47311" and not made.pool.accept_shared_secret and made.pool.own_meeting_point
    assert [u.name for u in made.units] == ["cpu"] and made.units[0].memory_gib == 4.0
    assert (settings.parent / "secrets" / "key").stat().st_mode & 0o777 == 0o600
    assert (settings.parent / "secrets" / "pool").is_dir()
    assert installs == [["install-service", "--settings", str(settings.resolve())]]
    import dataclasses

    planned = plan(dataclasses.replace(made, whole_models="/cache/whole"), A_MAC)  # the host gives it its models' folder
    assert planned.meet and planned.front and [w.device for w in planned.workers] == ["someones-macbook-pro.cpu"]


def test_a_new_pool_serves_the_larger_default_on_a_machine_lending_enough_now_and_the_named_one_where_one_is_named(tmp_path):
    from fjotur.host.memory_now import Reading
    from fjotur.host.plan import read_settings

    gib = 1024**3
    for folder, available, named, served in (("full", 10, None, "Qwen/Qwen2.5-1.5B-Instruct"), ("empty", 14, None, "Qwen/Qwen3.5-4B"),
                                              ("named", 14, "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct")):
        settings = tmp_path / folder / "host.toml"  # 16 GiB, 4 kept by default: 6 or 10 lent
        code, said = run(["pool", "create", "--no-wait", "--yes", "--settings", str(settings), *(["--model", named] if named else [])],
                         tmp_path, reach=Reach(), stock=lambda: A_MAC, memory_now=lambda: Reading(16 * gib, available * gib))
        assert code == 0 and read_settings(settings.read_text()).front.model == served
        assert (f"serving {served}: it could lend" in said) is (named is None)
        lent = {"Qwen/Qwen2.5-0.5B-Instruct": 1.7, "Qwen/Qwen2.5-1.5B-Instruct": 2.9, "Qwen/Qwen3.5-4B": 6.1}[served]
        assert [u.memory_gib for u in read_settings(settings.read_text()).units] == [lent]  # what the model takes, not a quarter


def test_a_new_pools_driver_lends_to_its_own_pool_under_a_credential_of_its_own(tmp_path):
    """The driver takes only machines with credentials; its own units come in with one, as every other machine's do."""
    import dataclasses
    import json

    from fjotur.host.__main__ import secrets_for, with_paths_from
    from fjotur.host.plan import plan, read_settings
    from fjotur.members import Credential, Members

    settings = tmp_path / "conf" / "host.toml"
    settings.parent.mkdir()
    code, _ = run(["pool", "create", "--no-wait", "--settings", str(settings)], tmp_path, reach=Reach(), stock=lambda: A_MAC,
                  run_host=lambda words: None, ask=lambda prompt: "", node="Someones-MacBook-Pro.local")
    assert code == 0
    made = with_paths_from(read_settings(settings.read_text()), settings.parent)
    path = settings.parent / "secrets" / "credential.json"
    assert made.credential_file == str(path.resolve()) and path.stat().st_mode & 0o777 == 0o600
    own = Credential.from_json(json.loads(path.read_text()))
    members = Members(settings.parent / "secrets" / "pool")  # what the meeting point checks a handshake against
    assert members.machine_of(own.identity()) == "someones-macbook-pro" and members.role_of(own.identity()) == "owner"
    assert members.secret_for(own.identity()) == own.secret.encode()
    assert "FJOTUR_SECRET" not in secrets_for(made, {}, read=lambda p: "k")  # no shared secret is needed, or made up
    worker = plan(dataclasses.replace(made, whole_models="/cache/whole"), A_MAC).workers[0]
    assert worker.args[worker.args.index("--credential-file") + 1] == str(path.resolve())


def test_a_machine_that_joins_lends_what_its_owner_says_yes_to(tmp_path):
    import re

    from fjotur.host.plan import read_settings
    from fjotur.members import Members
    from fjotur.transport import MeetingPoint

    driver = tmp_path / "mini" / "host.toml"
    driver.parent.mkdir()
    driver.write_text('machine = "mini"\nkey_file = "secrets/key"\n[front]\nmodel = "m"\nlayers = 2\nmeet_port = 1\nhttp_port = 2\n')
    point = MeetingPoint(None, members=Members(driver.parent / "secrets" / "pool"))
    try:
        at = f"127.0.0.1:{point.address[1]}"
        run(["pool", "create", "--address", at, "--settings", str(driver)], tmp_path)
        for machine, answer, lent in (("mbp", "", ["cpu"]), ("pc", "n", [])):
            text = re.search(r"^  (fj1\.\S+)$", run(["invite", machine, "--settings", str(driver)], tmp_path)[1], re.M).group(1)
            joiner = tmp_path / machine / "host.toml"
            code, said = run(["join", text, "--no-install", "--settings", str(joiner)], tmp_path / f"{machine}home",
                             stock=lambda: A_MAC, ask=lambda prompt: answer)
            assert code == 0 and "this machine would lend:" in said
            assert [u.name for u in read_settings(joiner.read_text()).units] == lent
    finally:
        point.close()


def test_setup_waits_for_the_network_and_says_each_problem_once(tmp_path):
    states = [["Tailscale is not installed: install it"], ["Tailscale is not installed: install it"], ["Tailscale is not logged in"], []]

    class Changing(Reach):
        def problems(self):
            return states.pop(0) if len(states) > 1 else states[0]

    slept = []
    out = io.StringIO()
    code = main(["setup", "--check", "--wait"], environ={}, out=out, system="Darwin", home=tmp_path, run_host=lambda w: None,
                reach=Changing(), stock=lambda: A_MAC, sleep=slept.append)
    said = out.getvalue()
    assert code == 0 and said.count("waiting: Tailscale is not installed") == 1 and "waiting: Tailscale is not logged in" in said
    assert slept == [5.0, 5.0, 5.0] and "this machine is 100.64.0.7" in said and "cpu: the processor, 4 GiB" in said
    code, said = run(["setup", "--check"], tmp_path, reach=Reach(["Tailscale is not logged in"]))
    assert code == 2 and "not yet: Tailscale is not logged in" in said


def test_after_setting_up_the_owner_hears_what_it_is_doing_until_it_is_ready(tmp_path):
    from fjotur import snapshot
    from fjotur.app import follow

    downloading = {"models": {"o/m": {"whole": {"state": "downloading", "done_bytes": 2**30, "total_bytes": 4 * 2**30}}},
                   "processes": {"x.cpu": {"state": "waiting", "waiting_for": "no model to offer until o/m is downloaded"}}}
    running = {"models": {"o/m": {"whole": {"state": "ready", "done_bytes": 4 * 2**30, "total_bytes": 4 * 2**30}}},
               "processes": {"x.cpu": {"state": "running"}}}
    states, said, now = [downloading, downloading, running], [], [1000.0]

    def sleep(seconds):
        now[0] += seconds
        snapshot.write(tmp_path / "status.json", states.pop(0) if len(states) > 1 else states[0])

    snapshot.write(tmp_path / "status.json", downloading)
    assert follow(tmp_path, said.append, driver=False, clock=lambda: now[0], sleep=sleep)
    assert said == ["  downloading o/m: 25% of 4.0 GiB", "  x.cpu waits: no model to offer until o/m is downloaded"]
    said.clear()
    assert not follow(tmp_path / "nothing", said.append, driver=True, clock=lambda: now[0], sleep=sleep, most_s=20)
    assert said[-1].startswith("not ready yet")


@pytest.mark.parametrize("others, words", [({}, "it lends nothing yet"), ({"x.card": {"state": "running"}}, "the rest of what it lends runs")])
def test_a_machine_that_joined_and_is_short_of_memory_says_so_within_a_minute_and_that_it_is_in_the_pool(tmp_path, others, words):
    from fjotur import snapshot
    from fjotur.app import follow

    held = {"yielding": {"held": True, "why": "1.2 GiB short of what the owner keeps", "for": "memory"},
            "processes": {"x.cpu": {"state": "held"}, **others}}
    said, now = [], [1000.0]

    def sleep(seconds):
        now[0] += seconds
        snapshot.write(tmp_path / "status.json", held, clock=lambda: now[0])

    snapshot.write(tmp_path / "status.json", held, clock=lambda: now[0])
    assert not follow(tmp_path, said.append, driver=False, clock=lambda: now[0], sleep=sleep)
    assert now[0] - 1000.0 <= 60 and "1.2 GiB short" in " ".join(said)
    assert said[-1].startswith("joined, but ") and words in said[-1] and "not started" not in said[-1]
    assert said[-1].index("Keep for myself") < said[-1].index("closing some programs may")  # what works on every machine comes first


def test_a_join_with_no_one_to_ask_lends_what_is_proposed_and_one_stopped_at_the_question_keeps_its_invite(tmp_path):
    import re

    import pytest

    from fjotur.host.plan import read_settings
    from fjotur.members import Members
    from fjotur.transport import MeetingPoint

    driver = tmp_path / "mini" / "host.toml"
    driver.parent.mkdir()
    driver.write_text('machine = "mini"\nkey_file = "secrets/key"\n[front]\nmodel = "m"\nlayers = 2\nmeet_port = 1\nhttp_port = 2\n')
    point = MeetingPoint(None, members=Members(driver.parent / "secrets" / "pool"))
    try:
        run(["pool", "create", "--address", f"127.0.0.1:{point.address[1]}", "--settings", str(driver)], tmp_path)
        text = re.search(r"^  (fj1\.\S+)$", run(["invite", "mbp", "--settings", str(driver)], tmp_path)[1], re.M).group(1)
        joiner = tmp_path / "mbp" / "host.toml"

        def stopped(prompt):
            raise KeyboardInterrupt

        code, said = run(["join", text, "--no-install", "--settings", str(joiner)], tmp_path / "home", stock=lambda: A_MAC, ask=stopped)
        assert code == 130 and said.endswith("stopped\n")
        assert not (joiner.parent / "secrets" / "credential.json").exists()

        def nobody(prompt):
            raise EOFError

        code, said = run(["join", text, "--no-install", "--settings", str(joiner)], tmp_path / "home", stock=lambda: A_MAC, ask=nobody)
        assert code == 0 and [u.name for u in read_settings(joiner.read_text()).units] == ["cpu"]  # the invite was still good
    finally:
        point.close()


def test_a_settings_file_an_editor_began_with_a_byte_order_mark_is_read(tmp_path):
    from fjotur.app import _settings_data

    settings = tmp_path / "host.toml"
    settings.write_text('page_port = 47395\nmachine = "pc"\n', encoding="utf-8-sig")
    assert _settings_data(settings) == {"page_port": 47395, "machine": "pc"}


def test_a_status_file_being_read_on_windows_is_replaced_a_moment_later(tmp_path):
    import os

    from fjotur import snapshot

    refused = iter([PermissionError(5, "Access is denied"), PermissionError(5, "Access is denied")])

    def replace(part, path):
        error = next(refused, None)
        if error:
            raise error
        os.replace(part, path)

    waited = []
    snapshot.write(tmp_path / "pool.json", {"ready": True}, clock=lambda: 1.0, sleep=waited.append, replace=replace)
    assert snapshot.read(tmp_path / "pool.json", clock=lambda: 1.0)[0]["ready"] is True
    assert len(waited) == 2 and [p.name for p in tmp_path.iterdir()] == ["pool.json"]


def test_a_status_file_that_stays_refused_leaves_no_part_behind(tmp_path):
    import pytest

    from fjotur import snapshot

    def replace(part, path):
        raise PermissionError(5, "Access is denied")

    with pytest.raises(PermissionError):
        snapshot.write(tmp_path / "pool.json", {"ready": True}, sleep=lambda s: None, replace=replace)
    assert list(tmp_path.iterdir()) == []


def test_a_machine_says_the_version_of_the_code_it_runs_and_the_protocol_versions_it_speaks(tmp_path, monkeypatch):
    import importlib.metadata
    import tomllib

    from fjotur import app
    from fjotur.wire import NEWEST, OLDEST

    root = pathlib.Path(app.__file__).resolve().parents[2]
    source = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    # A deployed copy run beside an older install: the source's own version, not the install's.
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.0.1")
    assert app._version() == source
    assert app.versions() == {"version": app.VERSION, "wire_versions": [OLDEST, NEWEST]}


def test_a_pool_is_on_the_home_network_unless_a_tailnet_is_asked_for(tmp_path, monkeypatch):
    import fjotur.reach

    asked = []

    def reach_for(network, system):
        asked.append(network)
        return Reach(["stop here"])

    monkeypatch.setattr(fjotur.reach, "reach_for", reach_for)
    run(["setup", "--check"], tmp_path)
    run(["setup", "--check", "--network", "tailnet"], tmp_path)
    run(["pool", "create", "--settings", str(tmp_path / "host.toml")], tmp_path)
    assert asked == ["home network", "tailnet", "home network"]


def test_join_asks_for_the_invite_rather_than_taking_it_on_the_command_line(tmp_path):
    asked = []
    code, said = run(["join", "--no-wait", "--settings", str(tmp_path / "host.toml")], tmp_path,
                     ask=lambda prompt: asked.append(prompt) or "not an invite")
    assert code == 2 and asked and "invite" in asked[0] and "starts with fj1." in said

    def nobody(prompt):
        raise EOFError

    code, said = run(["join", "--no-wait", "--settings", str(tmp_path / "host.toml")], tmp_path, ask=nobody)
    assert code == 2 and "starts with fj1." in said


def test_join_itself_reaches_for_no_other_machine_the_host_does(tmp_path, monkeypatch):
    import socket

    from fjotur import joining, members

    def reached(*args, **kwargs):
        raise AssertionError("fjotur join reached across the network itself")

    monkeypatch.setattr(members, "take_invite", reached)
    monkeypatch.setattr(socket, "create_connection", reached)
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    text = members.encode_invite({"a": "mini.local:47311", "c": "abc", "k": "key", "m": "mbp", "p": "pool"})
    joiner = tmp_path / "mbp" / "host.toml"
    code, said = run(["join", text, "--no-wait", "--settings", str(joiner)], tmp_path, clock=lambda: now[0], sleep=sleep)
    assert code == 2 and "not joined yet" in said  # nothing traded it: no host ran
    assert joining.pending(joiner.parent) == text and (joiner.parent / "secrets" / "invite.json").stat().st_mode & 0o777 == 0o600
    from fjotur.host.plan import read_settings

    assert (read_settings(joiner.read_text()).join, read_settings(joiner.read_text()).machine) == ("mini.local:47311", "mbp")


def test_the_host_tries_again_while_the_pool_cannot_be_reached_and_says_why(tmp_path):
    from fjotur import joining, members, snapshot

    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mbp"\njoin = "mini.local:47311"\ncredential_file = "secrets/credential.json"\n')
    text = members.encode_invite({"a": "mini.local:47311", "c": "abc", "k": "key", "m": "mbp", "p": "pool"})
    joining.keep(tmp_path, text)
    tries, slept, said = [OSError(65, "No route to host"), OSError(65, "No route to host")], [], []

    def take(given):
        if tries:
            raise tries.pop(0)
        return members.Credential("id1", "mbp", "secret", "pool"), "mini.local:47311"

    joining.until_joined(settings, said.append, take=take, sleep=slept.append)
    assert slept == [3.0, 6.0] and len(said) == 2 and said[0].startswith("JOINING unreachable") and said[1] == "JOINED pool pool as mbp"
    found, _ = snapshot.read(tmp_path / joining.RESULT)
    assert found["state"] == "joined" and found["invite"] == "abc" and joining.pending(tmp_path) is None


def test_a_host_already_in_a_pool_given_an_invite_it_refused_goes_on_in_its_pool(tmp_path):
    from fjotur import joining, members, snapshot

    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mbp"\njoin = "mini.local:47311"\ncredential_file = "secrets/credential.json"\n')
    members.write_private(tmp_path / "secrets" / "credential.json", members.Credential("id1", "mbp", "s", "pool").to_json())
    text = members.encode_invite({"a": "mini.local:47311", "c": "spent", "k": "key", "m": "mbp", "p": "pool"})
    joining.keep(tmp_path, text)

    def take(given):
        raise ValueError("the pool did not take the invite: it is used up")

    def never(seconds):
        raise AssertionError("waited for another invite")

    said = []
    joining.until_joined(settings, said.append, take=take, sleep=never)
    assert "stays in the pool" in said[0] and snapshot.read(tmp_path / joining.RESULT)[0]["state"] == "refused"


def test_kept_off_the_local_network_it_says_macos_is_asking_then_after_30_seconds_that_it_was_refused(tmp_path):
    from fjotur import joining, members, snapshot

    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mbp"\njoin = "mini.local:47311"\ncredential_file = "secrets/credential.json"\n')
    text = members.encode_invite({"a": "mini.local:47311", "c": "abc", "k": "key", "m": "mbp", "p": "pool"})
    joining.keep(tmp_path, text)
    now, reasons = [0.0], []
    kept_off = [True, True, True, True, False, True]  # blocked; then on the network, the driver off; then blocked again

    def take(given):
        if kept_off:
            raise OSError(65, "No route to host")
        return members.Credential("id1", "mbp", "secret", "pool"), "mini.local:47311"

    def sleep(seconds):
        reasons.append(snapshot.read(tmp_path / joining.RESULT)[0]["reason"])
        now[0] += 10.0
        kept_off.pop(0)

    joining.until_joined(settings, lambda line: None, take=take, sleep=sleep, clock=lambda: now[0],
                         blocked=lambda: kept_off[0])
    assert reasons == ["asking", "asking", "asking", "denied", "unreachable", "asking"]


def test_join_says_why_it_waits_in_the_owners_language(tmp_path):
    from fjotur import joining, members, snapshot
    from fjotur.app import traded
    from fjotur.tray.words import words_for

    text = members.encode_invite({"a": "mini.local:47311", "c": "abc", "k": "key", "m": "mbp", "p": "pool"})
    steps = [("trying", "asking"), ("trying", "asking"), ("trying", "denied"), ("joined", None)]
    said, now = [], [0.0]

    def sleep(seconds):
        now[0] += seconds
        state, reason = steps.pop(0)
        joining.record(tmp_path, text, state, **({"reason": reason, "driver": "mini.local:47311"} if reason else {"pool": "p", "machine": "mbp"}))

    found = traded(tmp_path, text, said.append, clock=lambda: now[0], sleep=sleep, words=words_for(["zh-TW"]))
    assert found["state"] == "joined"
    assert said[1:] == ["  macOS 正在問要不要讓 Fjotur 尋找區域網路上的裝置，請按「允許」",
                        "  Fjotur 沒有區域網路的權限：到「系統設定 > 隱私權與安全性 > 區域網路」把 Fjotur 打開"]
    from fjotur.app import machine_named

    assert [machine_named(a) for a in ("Alexs-Mac-mini.local:47311", "100.64.0.7:47311", "[fd7a::1]:47311", "pc")] == \
        ["Alexs-Mac-mini", "100.64.0.7", "fd7a::1", "pc"]


def test_the_router_says_whether_macos_keeps_a_program_off_the_local_network():
    import errno
    import socket

    from fjotur.host.macos_app import local_network_blocked

    route = lambda words: "   route to: default\ndestination: default\n    gateway: 10.0.0.1\n  interface: en0\n"  # noqa: E731

    def connect_failing(errno_):
        def connect(address, timeout):
            assert address == ("10.0.0.1", 9)
            raise OSError(errno_, "said") if errno_ else socket.timeout("timed out")
        return connect

    assert local_network_blocked(route, connect_failing(errno.EHOSTUNREACH))  # no route to host, even to the router
    assert not local_network_blocked(route, connect_failing(errno.ECONNREFUSED))  # the router refused: reached
    assert not local_network_blocked(route, connect_failing(None))  # it said nothing: not known to be kept off
    assert not local_network_blocked(lambda words: "route: not in table\n", connect_failing(errno.EHOSTUNREACH))  # no router to ask


def test_a_driver_whose_meeting_point_the_host_gave_up_on_is_said_at_once_not_waited_on(tmp_path):
    from fjotur import snapshot
    from fjotur.app import follow

    gave_up = {"processes": {"meet": {"state": "gave up", "gave_up": "ended 6 times in 10 minutes"},
                             "mini.cpu": {"state": "gave up", "gave_up": "ended 6 times"}}}
    snapshot.write(tmp_path / "status.json", gave_up)
    said, slept = [], []
    assert not follow(tmp_path, said.append, driver=True, clock=lambda: 0.0, sleep=slept.append)
    assert slept == [] and "gave up on meet" in said[-1] and "mini.cpu" not in said[-1]


def test_a_drivers_unit_given_up_on_does_not_stop_the_wait_for_the_others_to_lay_a_model_out(tmp_path):
    from fjotur.app import stopped_for_good

    status = {"processes": {"mini.cpu": {"state": "gave up"}, "meet": {"state": "running"}}}
    assert stopped_for_good(status, driver=True) == [] and stopped_for_good(status, driver=False) == ["mini.cpu"]


def test_a_pool_made_before_that_no_host_runs_is_kept_running_when_made_again(tmp_path):
    driver = tmp_path / "host.toml"
    driver.write_text('machine = "mini"\nkey_file = "secrets/key"\n[front]\nmodel = "m"\nlayers = 2\nmeet_port = 1\nhttp_port = 2\n'
                      '\n[pool]\nfolder = "secrets/pool"\naddress = "127.0.0.1:1"\n')
    installs = []
    code, said = run(["pool", "create", "--settings", str(driver)], tmp_path, run_host=installs.append, clock=lambda: 1000.0)
    assert code == 0 and installs == [["install-service", "--settings", str(driver)]] and "kept running now" in said
    snapshot.write(tmp_path / "status.json", {"machine": "mini"}, clock=lambda: 990.0)  # a host runs it
    installs.clear()
    code, said = run(["pool", "create", "--settings", str(driver)], tmp_path, run_host=installs.append, clock=lambda: 1000.0)
    assert code == 0 and installs == [] and "kept running now" not in said


def test_the_installer_ends_by_keeping_the_host_running_and_opening_its_page(tmp_path):
    hosts, opened, slept = [], [], []
    answering = iter([False, False, False, True])
    code, said = run(["setup"], tmp_path, run_host=hosts.append, page_answers=lambda port: next(answering),
                     open_page=lambda url: opened.append(url) or True, sleep=slept.append)
    assert code == 0 and hosts and hosts[0][0] == "install-service" and slept == [1.0, 1.0]
    assert opened == ["http://127.0.0.1:47315/"] and "make a pool" in said
    assert (config_folder("Darwin", {}, tmp_path) / "settings-path").exists()  # every later `fjotur` finds the settings


def test_a_host_running_already_is_left_as_it_is_and_no_browser_is_opened_over_ssh(tmp_path):
    hosts, opened = [], []
    out = io.StringIO()
    code = main(["setup"], environ={"SSH_CONNECTION": "1 2 3 4"}, out=out, system="Darwin", home=tmp_path, run_host=hosts.append,
                page_answers=lambda port: True, open_page=lambda url: opened.append(url) or True)
    assert code == 0 and not hosts and not opened and "its page: http://127.0.0.1:47315/ (`fjotur open --no-browser`" in out.getvalue()


def test_a_page_that_never_answers_is_said_rather_than_waited_on_for_ever(tmp_path):
    slept = []
    code, said = run(["setup"], tmp_path, page_answers=lambda port: False, open_page=lambda url: True, sleep=slept.append)
    assert code == 1 and len(slept) == 120 and "does not answer yet" in said and "fjotur logs" in said


def test_while_waiting_a_unit_held_for_memory_is_said_with_where_the_owner_sets_what_it_keeps():
    from fjotur.app import progress_lines

    status = {"yielding": {"held": True, "why": "2.7 GiB short of what the owner keeps", "for": "memory"},
              "processes": {"mac.cpu": {"state": "held"}}}
    lines = progress_lines(status, None)
    assert lines[0] == "mac.cpu held: 2.7 GiB short of what the owner keeps"
    assert "Keep for myself" in lines[1] and "keep_free_gib" in lines[1]
    held_for_input = {"yielding": {"held": True, "why": "the owner is using this machine", "for": "input"},
                      "processes": {"mac.cpu": {"state": "held"}}}
    assert progress_lines(held_for_input, None) == ["mac.cpu held: the owner is using this machine"]


def test_a_join_stops_before_the_invite_is_used_where_the_engine_could_not_be_built(tmp_path):
    from fjotur.members import encode_invite

    why = "the C side could not be built here: failed to map segment (/tmp is mounted so that nothing in it may run)"
    broken = {**A_MAC, "engines": [{"engine": "whole-cpu", "usable": None, "reason": why, "detail": {}}]}
    text = encode_invite({"a": "127.0.0.1:1", "c": "00", "k": "k", "m": "box", "p": "p"})
    settings = tmp_path / "box" / "host.toml"
    code, said = run(["join", text, "--yes", "--no-install", "--settings", str(settings)], tmp_path / "home", stock=lambda: broken)
    assert code == 2 and why in said and "the invite is not used" in said and not settings.parent.exists()


AN_INVITE = {"a": "mini.local:47311", "c": "abc", "k": "key", "m": "mbp", "p": "pool"}


def test_an_invite_not_copied_whole_or_mistyped_is_said_to_be_so(tmp_path):
    from fjotur.members import encode_invite

    text = encode_invite(AN_INVITE)
    for wrong in (text[:-12], text[:20] + "A" + text[21:], text[:30], "fj1.", "fj1.e30", "fj1.W10"):
        code, said = run(["join", "--settings", str(tmp_path / "host.toml")], tmp_path, ask=lambda prompt, wrong=wrong: wrong)
        assert code == 2 and "copy all of it" in said, wrong
        assert not (tmp_path / "host.toml").exists()


def test_a_join_run_again_after_its_host_took_the_invite_goes_on_rather_than_being_refused(tmp_path, monkeypatch):
    from fjotur import joining, members

    monkeypatch.setattr(members, "leave_pool", lambda address, credential: None)  # no pool is reached

    text, settings = members.encode_invite(AN_INVITE), tmp_path / "host.toml"

    def stopped(seconds):
        raise KeyboardInterrupt

    code, said = run(["join", text, "--settings", str(settings)], tmp_path, sleep=stopped)
    assert code == 130 and "goes on in the background" in said and joining.pending(tmp_path) == text
    joining.until_joined(settings, lambda line: None, take=lambda given: (members.Credential("id1", "mbp", "s", "pool"), "mini.local:47311"))
    asked = []

    def host(words, answer=lambda address, credential: asked.append(address)):
        def never(given):
            raise AssertionError("traded a second time")

        def waits(seconds):
            if seconds != joining.ASK_AGAIN_S:
                raise HostWaits

        try:
            joining.until_joined(settings, lambda line: None, take=never, ask=answer, sleep=waits)
        except HostWaits:
            pass

    again = ["join", text, "--no-wait", "--settings", str(settings)]
    code, said = run(again, tmp_path, run_host=host)
    assert code == 0 and "took this invite already" in said and "joined pool pool as mbp" in said and len(asked) == 1
    assert joining.pending(tmp_path) is None

    def taken_out(address, credential):
        asked.append(address)
        raise ssl.SSLError("the pool does not know this credential")

    code, said = run(again, tmp_path, run_host=lambda words: host(words, taken_out))
    assert code == 2 and "does not know this machine any more" in said and "new invite" in said and "joined pool" not in said and len(asked) == 3

    def off(address, credential):
        raise ConnectionRefusedError("off")

    joining.record(tmp_path, text, "joined", pool="pool", machine="mbp")
    now = iter(range(0, 10**6, 400))
    code, said = run(again, tmp_path, run_host=lambda words: host(words, off), languages=lambda: ["en"], clock=lambda: float(next(now)), sleep=lambda seconds: None)
    assert code == 2 and "any more" not in said and "not joined yet" in said  # the pool is off: nothing is known of it
    joining.record(tmp_path, text, "joined", pool="pool", machine="mbp")
    run(["leave", "--settings", str(settings)], tmp_path)
    assert joining.taken(settings, text) is None


def test_a_pool_is_not_made_where_another_program_has_one_of_its_ports(tmp_path):
    settings, hosts = tmp_path / "host.toml", []
    code, said = run(["pool", "create", "--yes", "--settings", str(settings)], tmp_path, reach=Reach(), run_host=hosts.append,
                     port_free=lambda port: port != 47312, listening=lambda port: port == 47312)
    assert code == 2 and "port 47312 is already taken" in said and "47311" not in said
    assert not settings.exists() and not hosts


def test_a_new_pool_that_does_not_come_up_is_not_followed_by_the_next_step(tmp_path):
    from fjotur import snapshot

    host = lambda words: snapshot.write(tmp_path / "status.json", {"processes": {"front": {"state": "gave up", "gave_up": "ended 6 times"}}},
                                        clock=lambda: 1000.0)
    code, said = run(["pool", "create", "--yes", "--settings", str(tmp_path / "host.toml")], tmp_path, reach=Reach(), stock=lambda: A_MAC,
                     run_host=host, clock=lambda: 1000.0)
    assert code == 1 and "gave up on front" in said and "next:" not in said


def test_what_a_new_pool_waits_for_is_said_without_a_none_or_a_size_of_nothing():
    from fjotur.app import progress_lines

    said = progress_lines({"models": {"m": {"front": {"state": "downloading", "done_bytes": 0, "total_bytes": 11 * 2**20}}}},
                          {"models": {"m": {"layout": None, "why_not": None}}})
    assert said == ["downloading m: 0% of 11 MiB", "m: not served yet"]


def test_another_programs_page_is_not_taken_for_fjoturs(tmp_path):
    import http.server
    import threading

    from fjotur.app import _listening, _page_answers

    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        assert _listening(port) and not _page_answers(port)
    finally:
        server.shutdown()
        server.server_close()
    hosts = []
    code, said = run(["setup"], tmp_path, run_host=hosts.append, page_answers=lambda port: False, listening=lambda port: True,
                     sleep=lambda seconds: None)
    assert code == 1 and hosts and "another program's on this machine" in said and "already" not in said
    code, said = run(["open", "--no-browser"], tmp_path, page_answers=lambda port: False, listening=lambda port: True)
    assert code == 2 and "another program's" in said


def test_the_installers_last_words_say_a_new_terminal_is_needed_for_the_command(tmp_path):
    code, said = run(["setup"], tmp_path, page_answers=lambda port: True, open_page=lambda url: True)
    assert code == 0 and "open a new terminal window" in said


def test_a_machine_kept_out_of_the_pool_is_not_said_to_be_ready():
    from fjotur.app import ready

    unit = {"state": "running", "cannot_join": "refused: another device holds that name"}
    assert not ready({"processes": {"pc.cpu": unit}}, None, driver=False)
    assert ready({"processes": {"pc.cpu": {**unit, "cannot_join": None}}}, None, driver=False)


def test_what_is_said_into_a_file_whose_code_page_lacks_a_letter_is_still_said(tmp_path):
    file = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    assert main(["status", "--settings", str(tmp_path / "\u2192.toml")], environ={}, out=file, system="Windows", home=tmp_path, page_answers=lambda port: False) == 0
    file.flush()
    assert b"?.toml" in file.buffer.getvalue()


def test_what_a_machine_lends_is_not_asked_of_settings_that_are_not_there(tmp_path):
    hosts = []
    code, said = run(["lend", "--settings", str(tmp_path / "host.toml")], tmp_path, run_host=hosts.append)
    assert code == 2 and "in no pool yet" in said and not hosts


def test_status_says_what_a_waiting_process_waits_for_and_why_a_model_cannot_be_had():
    from fjotur.app import status_lines

    state = {"machine": "mini", "join": "127.0.0.1:47311", "driver": True,
             "processes": {"front": {"state": "waiting", "waiting_for": "the text files of m are downloading"}},
             "models": {"m": {"front": {"state": "failed", "error": "it needs 2.6 GiB free; the disk has 0.4 GiB"}}}}
    said = "\n".join(status_lines(state, 1.0, None))
    assert "the text files of m are downloading" in said and "m cannot be had here: it needs 2.6 GiB free" in said


def _new_pool_that_says(tmp_path, status, *more):
    """``fjotur pool create`` on a machine whose host then says ``status``; the time it took, what it returned and said."""
    from fjotur import snapshot

    now = [1000.0]

    def sleep(seconds):
        now[0] += seconds

    def host(words):
        if words[0] == "install-service":
            snapshot.write(tmp_path / "status.json", status, clock=lambda: now[0])

    code, said = run(["pool", "create", "--yes", "--settings", str(tmp_path / "host.toml"), *more], tmp_path, reach=Reach(),
                     stock=lambda: A_MAC, run_host=host, clock=lambda: now[0], sleep=sleep)
    return now[0] - 1000.0, code, said


HELD_FOR_MEMORY = {"yielding": {"held": True, "why": "0.1 GiB short of what the owner keeps", "for": "memory"},
                   "processes": {"mini.cpu": {"state": "held"}}}


def test_a_new_pool_short_of_memory_says_so_within_a_minute_with_the_line_to_type(tmp_path):
    took, code, said = _new_pool_that_says(tmp_path, HELD_FOR_MEMORY, "--model", "Qwen/Qwen2.5-1.5B-Instruct")
    assert code == 1 and took <= 60 and "0.1 GiB short" in said and "next:" not in said
    assert "fjotur pool create --model Qwen/Qwen2.5-0.5B-Instruct`" in said


def test_a_new_pool_with_no_room_on_the_disk_says_so_at_once(tmp_path):
    status = {"models": {"Qwen/Qwen2.5-0.5B-Instruct": {"whole": {"state": "failed", "no_room": True, "error": "it needs 2.6 GiB free; the disk has 0.4 GiB"}}}}
    took, code, said = _new_pool_that_says(tmp_path, status)
    assert code == 1 and took == 0 and "2.6 GiB free" in said and "free that much on the disk" in said
    assert "--model" not in said.rpartition("not started")[2]  # the smallest is served already: no smaller one to name


def test_the_line_it_names_makes_the_same_pool_serve_the_smaller_model(tmp_path):
    from fjotur.host.memory_now import Reading
    from fjotur.host.plan import read_settings

    settings, gib, hosts = tmp_path / "host.toml", 1024**3, []
    _new_pool_that_says(tmp_path, HELD_FOR_MEMORY, "--model", "Qwen/Qwen2.5-1.5B-Instruct")
    settings.write_text(settings.read_text().replace('args = ["--anyone"]', 'args = ["--anyone", "--context-of", "Qwen/Qwen2.5-1.5B-Instruct=4096"]'))
    (tmp_path / "serve_change.json").write_text('{"state": "loading"}')
    before = read_settings(settings.read_text())
    key = (tmp_path / "secrets" / "key").read_text()
    again = ["pool", "create", "--no-wait", "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--settings", str(settings)]
    code, said = run(again, tmp_path, run_host=hosts.append, memory_now=lambda: Reading(16 * gib, 7 * gib))
    after = read_settings(settings.read_text())
    assert code == 0 and hosts and after.front.model == "Qwen/Qwen2.5-0.5B-Instruct" and after.front.layers == 24
    assert after.front.args == before.front.args  # the length chosen for the model before is there for when it is served again
    assert not (tmp_path / "serve_change.json").exists()
    assert after.pool == before.pool and (tmp_path / "secrets" / "key").read_text() == key  # the same pool, its invites good
    assert after.units[0].memory_gib == 1.2  # its weights and one request, of 3 GiB to lend


def test_a_machine_that_left_its_pool_does_not_say_it_lends_to_it(tmp_path, monkeypatch):
    from fjotur import members, snapshot

    monkeypatch.setattr(members, "leave_pool", lambda address, credential: None)  # no pool is reached
    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mbp"\njoin = "mini.local:47311"\ncredential_file = "secrets/credential.json"\n')
    members.write_private(tmp_path / "secrets" / "credential.json", members.Credential("id1", "mbp", "s", "pool").to_json())
    snapshot.write(tmp_path / "status.json", {"machine": "mbp", "join": "mini.local:47311", "processes": {}})
    assert "lends to the pool" in run(["status", "--settings", str(settings)], tmp_path)[1]
    run(["leave", "--settings", str(settings)], tmp_path)
    said = run(["status", "--settings", str(settings)], tmp_path)[1]
    assert "left its pool" in said and "lends to the pool" not in said
    run(["join", members.encode_invite(AN_INVITE), "--no-wait", "--settings", str(settings)], tmp_path, clock=iter(range(0, 10**6, 700)).__next__)
    assert "left its pool" not in run(["status", "--settings", str(settings)], tmp_path)[1]
    run(["leave", "--settings", str(settings)], tmp_path)
    run(["install", "--settings", str(settings)], tmp_path)
    assert "left its pool" not in run(["status", "--settings", str(settings)], tmp_path)[1]


def test_a_pool_that_serves_goes_to_a_larger_model_once_there_is_memory_and_nothing_is_cut_off(tmp_path):
    from fjotur import snapshot
    from fjotur.host.memory_now import Reading
    from fjotur.host.plan import read_settings

    settings, gib, small, larger = tmp_path / "host.toml", 1024**3, "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
    code, said = run(["pool", "create", "--yes", "--no-wait", "--settings", str(settings)], tmp_path, reach=Reach(),
                     stock=lambda: A_MAC, memory_now=lambda: Reading(16 * gib, 7 * gib))  # 3 to lend: 1.9 short of 4.9
    assert code == 0 and "with 1.9 GiB more memory free" in said and f"`fjotur pool create --model {larger}`" in said
    made = settings.read_text()

    def switch(available, *more, working=False, age=0.0, **given):
        snapshot.write(tmp_path / "pool.json", {"machines": {read_settings(made).machine: {}},
                                                "models": {small: {"layout": "24 layers on mini.cpu", "working": working}}},
                       clock=lambda: 1000.0 - age)
        return run(["pool", "create", "--no-wait", "--model", larger, "--settings", str(settings), *more], tmp_path,
                   memory_now=lambda: Reading(16 * gib, int(available * gib)), clock=lambda: 1000.0, **given)

    def nobody(prompt):
        raise EOFError

    code, said = switch(9, "--yes", working=True)
    assert code == 2 and "being answered" in said and settings.read_text() == made
    code, said = switch(6, "--yes")  # 2 to lend, 2.4 needed: what the model served holds is not counted on
    assert code == 2 and "nothing changed" in said and settings.read_text() == made
    for answers in (lambda prompt: "", nobody):  # not downloaded: the pool would answer nothing meanwhile
        code, said = switch(9, ask=answers)
        assert code == 2 and "to download" in said and "nothing changed" in said and settings.read_text() == made
    (tmp_path / "batches.db").write_text("not a ledger, whatever it is, and long enough to be looked into" * 20)
    code, said = switch(9, "--yes")
    assert code == 2 and "cannot be read" in said and settings.read_text() == made
    (tmp_path / "batches.db").write_text("")
    code, said = switch(9, ask=lambda prompt: "y")
    after = read_settings(settings.read_text())
    assert code == 0 and f"in place of {small}" in said and after.front.model == larger and after.units[0].memory_gib == 2.9
    assert f"to go back: `fjotur pool create --model {small}`" in said
    settings.write_text(made)
    assert switch(9, working=True, age=120.0)[0] == 0  # said by a front that runs no more: nothing is being answered


def test_a_model_here_already_is_changed_to_without_a_question(tmp_path):
    from fjotur import snapshot

    settings, larger = tmp_path / "host.toml", "Qwen/Qwen2.5-1.5B-Instruct"
    run(["pool", "create", "--yes", "--no-wait", "--settings", str(settings)], tmp_path, reach=Reach(), stock=lambda: A_MAC)
    snapshot.write(tmp_path / "pool.json", {"models": {"Qwen/Qwen2.5-0.5B-Instruct": {"layout": "24 layers on mini.cpu"}}})
    snapshot.write(tmp_path / "status.json", {"models": {larger: {"front": {"state": "ready"}, "whole": {"state": "ready"}}}})

    def asked(prompt):
        raise AssertionError(prompt)

    assert run(["pool", "create", "--no-wait", "--model", larger, "--settings", str(settings)], tmp_path, ask=asked)[0] == 0


def test_a_machine_too_small_for_a_larger_model_is_not_told_to_free_memory_for_one():
    from fjotur.setup import larger_default

    assert larger_default(1.0, 4.0) is None  # 8 GB, 4 of it kept
    assert larger_default(3.0, 12.0)[0] == "Qwen/Qwen2.5-1.5B-Instruct" and larger_default(6.0, 12.0)[0] == "Qwen/Qwen3.5-4B"
    assert larger_default(9.0, 12.0) is None


def test_an_open_batch_is_seen_beside_the_host_that_keeps_it(tmp_path):
    from fjotur.batch.ledger import DONE, Ledger, open_in

    assert open_in(tmp_path / "batches.db") == 0
    book = Ledger(str(tmp_path / "batches.db"), lambda: 1000.0)  # the host's own, not tables made up for the test
    for _ in range(2):
        book.create("owner", "m", "summarize", {"kind": "text"}, {"max_tokens": 8, "temperature": 0}, [("a.txt", "a")])
    assert open_in(tmp_path / "batches.db") == 2
    book.commit(book.to_do(1)[0], DONE, "said")
    assert open_in(tmp_path / "batches.db") == 1


def test_what_a_host_said_before_a_new_wait_began_is_not_taken_for_how_it_goes(tmp_path):
    from fjotur import snapshot
    from fjotur.app import cannot_start, follow

    now, name = [1000.0], "Qwen/Qwen2.5-0.5B-Instruct"
    no_room = {"models": {"another": {"whole": {"state": "failed", "no_room": True, "error": "full"}}}}
    snapshot.write(tmp_path / "status.json", {**no_room, "models": {name: no_room["models"]["another"]}}, clock=lambda: 990.0)

    def sleep(seconds):
        now[0] += seconds
        snapshot.write(tmp_path / "pool.json", {"models": {name: {"layout": "24 layers on mini.cpu"}}}, clock=lambda: now[0])

    assert follow(tmp_path, lambda line: None, driver=True, clock=lambda: now[0], sleep=sleep, model=name)
    assert cannot_start(no_room) == "disk" and cannot_start(no_room, name) is None  # another model's download is not this one's


def test_a_pool_that_serves_keeps_its_model_where_the_new_one_fits_neither_its_machines_nor_the_disk(tmp_path):
    """A machine that has just left is still listed in the pool's view: it lends nothing, and does not excuse the look."""
    from fjotur import snapshot
    from fjotur.host.memory_now import Reading
    from fjotur.host.plan import read_settings

    settings, gib, small, large = tmp_path / "host.toml", 1024**3, "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-14B-Instruct"
    run(["pool", "create", "--yes", "--no-wait", "--settings", str(settings)], tmp_path, reach=Reach(), stock=lambda: A_MAC)
    made = settings.read_text()

    def switch(devices, laptop_gib, disk_gib=100):
        snapshot.write(tmp_path / "status.json", {"disk_free_bytes": disk_gib * gib})
        snapshot.write(tmp_path / "pool.json", {"devices": devices, "models": {small: {"layout": "24 layers on mini.cpu"}},
                       "machines": {read_settings(made).machine: {}, "laptop": {"units": {"laptop.cpu": {"memory_bytes": laptop_gib * gib}}}}})
        return run(["pool", "create", "--no-wait", "--yes", "--model", large, "--settings", str(settings)], tmp_path,
                   memory_now=lambda: Reading(16 * gib, 7 * gib))

    code, said = switch({}, 40)  # it left
    assert code == 2 and "nothing changed" in said and settings.read_text() == made
    code, said = switch({"laptop.cpu": {}}, 1)  # here, and lending little
    assert code == 2 and "the pool's machines can lend now" in said and settings.read_text() == made
    code, said = switch({"laptop.cpu": {}}, 40, disk_gib=8)
    assert code == 2 and "the disk has 8.0 GiB" in said and settings.read_text() == made
    assert switch({"laptop.cpu": {}}, 40)[0] == 0 and read_settings(settings.read_text()).front.model == large


def test_a_port_a_pool_just_removed_leaves_behind_is_waited_for_and_another_programs_is_not(tmp_path):
    slept = []
    make = ["pool", "create", "--yes", "--no-wait", "--settings", str(tmp_path / "host.toml")]
    code, said = run(make, tmp_path, reach=Reach(), port_free=lambda port: False, listening=lambda port: True, sleep=slept.append)
    assert code == 2 and "already taken" in said and not slept
    code, said = run(make, tmp_path, reach=Reach(), port_free=lambda port: len(slept) >= 3, sleep=slept.append)
    assert code == 0 and len(slept) == 3


def test_the_smaller_model_named_is_one_this_machine_has_room_for():
    from fjotur.setup import smaller_default

    size = {"Qwen/Qwen2.5-14B-Instruct": 14, "Qwen/Qwen3.5-4B": 5, "Qwen/Qwen2.5-1.5B-Instruct": 2, "Qwen/Qwen2.5-0.5B-Instruct": 1}.get
    named = lambda model, lendable=None: smaller_default(model, size, lendable)
    assert named("Qwen/Qwen2.5-14B-Instruct", 3.0) == named("Qwen/Qwen2.5-14B-Instruct") == "Qwen/Qwen2.5-0.5B-Instruct"
    assert named("Qwen/Qwen2.5-14B-Instruct", 9.0) == "Qwen/Qwen3.5-4B" and named("Qwen/Qwen2.5-0.5B-Instruct", 9.0) is None


def test_a_machine_whose_host_runs_on_is_not_said_to_lend_nothing(tmp_path):
    """``fjotur leave --no-uninstall`` where the driver could not be told: the host runs, and its credential is good."""
    from fjotur import members, snapshot

    settings = tmp_path / "host.toml"
    settings.write_text('machine = "box"\njoin = "127.0.0.1:1"\ncredential_file = "secrets/credential.json"\n')
    members.write_private(tmp_path / "secrets" / "credential.json", members.Credential("id1", "box", "s", "pool").to_json())
    code, said = run(["leave", "--no-uninstall", "--settings", str(settings)], tmp_path)
    assert "could not tell the pool" in said
    snapshot.write(tmp_path / "status.json", {"machine": "box", "join": "127.0.0.1:1", "processes": {"box.cpu": {"state": "running"}}})
    said = run(["status", "--settings", str(settings)], tmp_path)[1]
    assert "lends nothing" not in said and "box.cpu: running" in said


def test_an_invite_whose_address_is_not_one_is_not_whole_and_does_not_end_the_host_that_kept_it(tmp_path):
    from fjotur import members

    for wrong in (5, "", "driver.example", ["192.0.2.7"]):
        with pytest.raises(ValueError, match="not whole"):
            members.decode_invite(members.encode_invite({**AN_INVITE, "i": wrong}))
    for right in ("192.0.2.7", "2001:db8::7"):
        assert members.decode_invite(members.encode_invite({**AN_INVITE, "i": right}))["i"] == right
    from fjotur import joining

    joining.keep(tmp_path, members.encode_invite({**AN_INVITE, "i": 5}))  # kept by a version that did not look

    def waits(seconds):
        raise HostWaits

    with pytest.raises(HostWaits):  # it waits for another invite, as for any the pool refuses; it does not end
        joining.until_joined(tmp_path / "host.toml", lambda line: None, sleep=waits)
    assert joining.pending(tmp_path) is None and "not whole" in snapshot.read(tmp_path / joining.RESULT)[0]["why"]


def test_the_machine_that_made_a_pool_does_not_give_its_place_in_it_to_an_invite(tmp_path):
    from fjotur import joining, members

    settings = tmp_path / "host.toml"
    run(["pool", "create", "--yes", "--no-wait", "--name", "mini", "--settings", str(settings)], tmp_path, reach=Reach(), stock=lambda: A_MAC)
    before = settings.read_text(), (tmp_path / "secrets" / "credential.json").read_text()
    own = members.invite(tmp_path / "secrets" / "pool", "laptop", "driver.example:47311")  # pasted on the wrong machine
    for text in (own, members.encode_invite(AN_INVITE)):  # or another's pool
        hosts = []
        code, said = run(["join", text, "--no-wait", "--settings", str(settings)], tmp_path, run_host=hosts.append)
        assert code == 2 and "this machine made a pool" in said and not hosts
        assert (settings.read_text(), (tmp_path / "secrets" / "credential.json").read_text()) == before
        assert joining.pending(tmp_path) is None  # and the invite is still good, for the machine it is for


def test_a_pool_whose_own_machine_lends_nothing_says_what_it_waits_for_and_how_the_others_join(tmp_path):
    def waited(seconds):
        raise AssertionError("waited for what only another machine can bring")

    code, said = run(["pool", "create", "--settings", str(tmp_path / "host.toml")], tmp_path, reach=Reach(), stock=lambda: A_MAC,
                     ask=lambda prompt: "n", sleep=waited)
    assert code == 0 and "this machine lends nothing" in said and "fjotur invite" in said


def test_a_request_that_comes_while_its_owner_is_asked_keeps_the_model_it_needs(tmp_path):
    settings, small, larger = tmp_path / "host.toml", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
    run(["pool", "create", "--yes", "--no-wait", "--settings", str(settings)], tmp_path, reach=Reach(), stock=lambda: A_MAC)
    made = settings.read_text()
    pool = lambda working: snapshot.write(tmp_path / "pool.json", {"models": {small: {"layout": "24 layers", "working": working}}})  # noqa: E731
    pool(False)

    def asked(prompt):
        pool(True)
        return "y"

    code, said = run(["pool", "create", "--no-wait", "--model", larger, "--settings", str(settings)], tmp_path, ask=asked)
    assert code == 2 and "being answered" in said and settings.read_text() == made


def test_stopping_the_host_is_noted_for_an_upgrade_until_it_is_kept_running_again(tmp_path):
    from fjotur.install_release import STOPPED

    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mbp"\n')
    run(["uninstall", "--settings", str(settings)], tmp_path)
    assert (tmp_path / STOPPED).exists()
    run(["install", "--settings", str(settings)], tmp_path)
    assert not (tmp_path / STOPPED).exists()


def test_the_machine_that_made_a_pool_is_not_taken_out_of_it_by_a_word(tmp_path):
    from fjotur import members

    settings, hosts = tmp_path / "host.toml", []
    run(["pool", "create", "--yes", "--no-wait", "--name", "mini", "--settings", str(settings)], tmp_path, reach=Reach(), stock=lambda: A_MAC)
    pool = members.Members(tmp_path / "secrets" / "pool")
    own = members.Credential.from_json(json.loads((tmp_path / "secrets" / "credential.json").read_text())).identity()
    for words in (["leave"], ["leave", "--purge"], ["pool", "remove", "mini"]):
        code, said = run([*words, "--settings", str(settings)], tmp_path, run_host=hosts.append)
        assert code == 2 and "nothing changed" in said and "fjotur uninstall" in said and not hosts
        assert pool.machine_of(own) == "mini" and settings.exists()


def test_an_invite_given_while_another_is_being_traded_is_kept_and_traded_next(tmp_path):
    from fjotur import joining, members

    settings = tmp_path / "host.toml"
    first, second = (members.encode_invite({**AN_INVITE, "c": code}) for code in ("first", "second"))
    traded = []

    def take(text):
        traded.append(text)
        if text == first:
            joining.keep(tmp_path, second)  # pasted meanwhile
            if refuses:
                raise ValueError("the pool did not take the invite: it is used up")
        return members.Credential("id1", "mbp", "s", "pool"), "driver.example:47311"

    for refuses in (False, True):
        traded.clear()
        joining.keep(tmp_path, first)
        joining.until_joined(settings, lambda line: None, take=take)
        assert traded == [first, second] and joining.pending(tmp_path) is None


@pytest.mark.parametrize("words", ["invite pc", "invite", "leave", "endpoint", "connect opencode", "pause", "resume", "pool remove pc"])
def test_a_command_of_a_pool_on_a_machine_in_none_says_how_one_is_made(tmp_path, words):
    code, said = run(words.split(), tmp_path, run_host=lambda words: pytest.fail("nothing is started"))
    assert code == 2 and "in no pool yet" in said and "fjotur pool create" in said and "fjotur join" in said


@pytest.mark.parametrize("words", ["invite pc", "leave", "endpoint", "connect opencode", "pool create --yes", "open --no-browser"])
def test_settings_with_a_mistake_in_them_are_said_to_be_that_with_the_line(tmp_path, words):
    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mbp"\njoin = \n')
    code, said = run([*words.split(), "--settings", str(settings)], tmp_path)
    assert code == 2 and "host.toml" in said and "line 2" in said and settings.read_text() == 'machine = "mbp"\njoin = \n'


def test_settings_the_host_cannot_use_are_said_with_why(tmp_path):
    def host(words):
        raise ValueError("the settings need 'machine'")
    (tmp_path / "host.toml").write_text("")
    code, said = run(["pause", "--settings", str(tmp_path / "host.toml")], tmp_path, run_host=host)
    assert code == 2 and "the settings need 'machine'" in said


def test_a_model_not_named_after_the_word_for_it_is_asked_for(tmp_path):
    code, said = run(["pool", "create", "--model"], tmp_path)
    assert code == 2 and "name of the model is missing" in said
