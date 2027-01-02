import dataclasses
import datetime
import hashlib
import io
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import time

import pytest

from fjotur.job.__main__ import main
from fjotur.job.here import LinuxTools, MacTools
from fjotur.job.run import Lend, Runner
from fjotur.job.spec import Refused, read
from fjotur.job.store import Desk, Folder, now_utc

NOW = datetime.datetime(2026, 11, 30, 3, 0, tzinfo=datetime.timezone.utc)


class Tools(LinuxTools if sys.platform == "linux" else MacTools):
    """The real processes and copies; the machine's facts and letters made up."""

    def __init__(self, free=32.0):
        super().__init__("test")
        self.free, self.letters = free, []
        self.loads = (0.0, 0.0, 16)  # made up: the machine running the tests may be busy

    def load(self):
        return self.loads

    def platform(self):
        return "macos-arm64"

    def processor(self):
        return "Test CPU"

    def free_memory_gib(self):
        return self.free

    def notify(self, caller, kind, text):
        self.letters.append((caller, kind, text))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def job(key, command, **more):
    return {"v": 1, "kind": "command", "key": key, "command": command,
            "resources": {"threads": 2, "memory_gib": 1, "max_minutes": 1}, **more}


@pytest.fixture
def place(tmp_path):
    folder = Folder(tmp_path / "jobs")
    tools = Tools()
    runner = Runner(folder, Lend(8, 16, ("research-project", "owner")), tools, say=lambda line: None, every=0.05)
    return folder, Desk(folder), runner, tools, tmp_path


def drive(runner, folder, caller, key, until=("done", "failed", "cancelled"), seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        runner.step()
        state = folder.state(caller, key)
        if state and state.get("state") in until:
            for attempt in list(runner.here.values()):
                if attempt.thread:
                    attempt.thread.join(5)
            return folder.state(caller, key)
        time.sleep(0.05)
    raise AssertionError(f"{key} is still {folder.state(caller, key)}")


def test_what_this_version_cannot_do_is_refused_not_left_out():
    with pytest.raises(Refused, match="does not know: colour"):
        read(job("a", ["x"], colour="red"), NOW)
    with pytest.raises(Refused, match=r"\{out:dir\}"):
        read(job("a", ["x", "{out:dir}"], outputs={"scores": {"max_bytes": 10}}), NOW)
    with pytest.raises(Refused) as e:
        read(job("a", ["x"], resources={"threads": 1, "memory_gib": 1, "max_minutes": 1, "gpu": "cuda"}), NOW)
    assert e.value.reason == "cannot_meet"
    with pytest.raises(Refused, match="HTTP entry"):
        read({**job("a", ["x"]), "kind": "chat"}, NOW)
    with pytest.raises(Refused, match="16000000"):
        read(job("a", ["x"], outputs={"o": {"max_bytes": 20_000_000, "return": True}}), NOW)
    with pytest.raises(Refused, match="sha256"):
        read(job("a", ["x"], inputs={"d": {"path": "/x"}}), NOW)
    with pytest.raises(Refused, match="deadline"):
        read(job("a", ["x"], deadline="2026-11-30T03:00:30+00:00"), NOW)


def test_a_job_runs_on_its_inputs_and_the_next_one_takes_its_output_without_it_leaving(place):
    folder, desk, runner, tools, tmp = place
    data = tmp / "mine.txt"
    data.write_bytes(b"cells\n")
    first = job("copy", ["/bin/cp", "{in:data}", "{out:copy}"], inputs={"data": {"path": str(data), "sha256": sha(b"cells\n")}},
                outputs={"copy": {"max_bytes": 100}}, group="g")
    second = job("count", ["/usr/bin/wc", "-c", "{in:copy}"], inputs={"copy": {"from": "copy", "output": "copy"}}, group="g",
                 after=["copy"], outputs={})
    assert desk.submit("research-project", first)["state"] == "received"
    desk.submit("research-project", second)
    state = drive(runner, folder, "research-project", "copy")
    assert state["state"] == "done", state
    out = state["outputs"]["copy"]
    assert out["sha256"] == sha(b"cells\n") and pathlib.Path(out["path"]).read_bytes() == b"cells\n"
    assert state["engine"]["threads"] == 2 and state["engine"]["thread_variables"]["OMP_NUM_THREADS"] == "2"
    assert state["command"] == ["/bin/cp", "in/data", "out/copy"]  # relative to its work folder: the same wherever it ran
    state = drive(runner, folder, "research-project", "count")
    assert state["state"] == "done", state
    assert "6" in state["log"]
    assert [s["key"] for s in desk.status("research-project", "g")] == ["copy", "count"]
    assert not (folder.job("research-project", "copy") / "work").exists()  # the work folder is cleared
    assert tools.letters[0][:2] == ("research-project", "info") and "copy" in tools.letters[0][2]


def test_the_same_key_is_the_same_job_and_other_content_under_it_is_refused(place):
    folder, desk, runner, tools, tmp = place
    j = job("k", ["/usr/bin/true"])
    desk.submit("owner", j)
    drive(runner, folder, "owner", "k")
    assert desk.submit("owner", j)["state"] == "done"
    with pytest.raises(Refused, match="other content"):
        desk.submit("owner", {**j, "command": ["/usr/bin/false"]})


def test_jobs_that_ended_long_ago_are_let_go_of_once_their_owner_says_so_and_what_is_still_needed_stays(place):
    folder, desk, runner, tools, tmp = place
    for caller, key in (("owner", "old"), ("owner", "read-from"), ("owner", "new"), ("research-project", "theirs")):
        desk.submit(caller, job(key, ["/bin/sh", "-c", "echo x > {out:made}"], outputs={"made": {"max_bytes": 100}}))
        assert drive(runner, folder, caller, key)["state"] == "done"
        if key != "new":
            path = folder.job(caller, key) / "state.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "ended": (now_utc() - datetime.timedelta(days=40)).isoformat()}))
    desk.submit("owner", job("reads", ["/usr/bin/wc", "{in:it}"], inputs={"it": {"from": "read-from", "output": "made"}}))  # not taken in yet

    said = desk.clear("owner", 30)
    assert said["jobs"] == 1 and set(said["callers"]) == {"owner"} and said["callers"]["owner"]["bytes"] > 0 and "--yes" in said["clear"]
    runner.step()
    assert folder.state("owner", "old")  # only said
    with pytest.raises(Refused, match="only this machine's owner"):
        desk.clear("research-project", 30, everyones=True)
    assert desk.clear("owner", 30, everyones=True)["jobs"] == 2
    out = io.StringIO()
    assert main(["clear", "--older-than", "30", "--yes", "--folder", str(folder.root)], environ={}, out=out) == 0 and '"asked"' in out.getvalue()
    lines, runner.say = [], lambda line: lines.append(line)
    assert drive(runner, folder, "owner", "reads")["state"] == "done"
    left = {(who.name, path.name) for who in folder.jobs.iterdir() for path in who.iterdir()}
    assert left == {("owner", "read-from"), ("owner", "new"), ("owner", "reads"), ("research-project", "theirs")}
    assert any(line.startswith("JOBS let go: 1 that ended before ") for line in lines)
    assert desk.clear("owner", 30, sure=True)["jobs"] == 1  # what was read from is needed no more
    out = io.StringIO()
    assert main(["clear", "--folder", str(folder.root)], environ={}, out=out) == 2 and "--older-than" in out.getvalue()


def test_a_hash_that_does_not_match_fails_the_job(place):
    folder, desk, runner, tools, tmp = place
    (tmp / "f").write_bytes(b"changed")
    desk.submit("owner", job("m", ["/usr/bin/true"], inputs={"f": {"path": str(tmp / "f"), "sha256": sha(b"original")}}))
    state = drive(runner, folder, "owner", "m")
    assert (state["state"], state["reason"]) == ("failed", "input_mismatch")


def test_cancel_stops_the_running_command_and_nothing_is_left(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("slow", ["/bin/sh", "-c", "sleep 60 & sleep 60"]))
    drive(runner, folder, "owner", "slow", until=("running",))
    time.sleep(0.3)
    desk.cancel("owner", "slow")
    state = drive(runner, folder, "owner", "slow")
    assert state["state"] == "cancelled" and state["attempts"][-1]["end"] == "cancelled"
    left = subprocess.run(["pgrep", "-f", "sleep 60 & sleep 60"], capture_output=True, text=True).stdout
    assert not left.strip()


def test_a_command_past_its_minutes_is_stopped(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("t", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 1, "max_minutes": 0.01}))
    state = drive(runner, folder, "owner", "t")
    assert (state["state"], state["reason"]) == ("failed", "timeout")


def test_a_runner_stopped_mid_job_starts_it_again_as_a_new_attempt(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("again", ["/bin/sleep", "30"]))
    drive(runner, folder, "owner", "again", until=("running",))
    runner.stop()
    assert folder.state("owner", "again")["state"] == "queued"
    fresh = Runner(folder, Lend(8, 16, ("owner",)), tools, say=lambda line: None, every=0.05)
    drive(fresh, folder, "owner", "again", until=("running",))
    attempts = folder.state("owner", "again")["attempts"]
    assert [a["end"] for a in attempts] == ["runner stopped", None]
    fresh.stop()


def test_a_job_marked_running_when_the_runner_starts_is_started_again(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("killed", ["/usr/bin/true"]))
    runner.take_requests()
    runner._write("owner", "killed", state="running", attempts=[{"device": "test", "started": "x", "end": None}])
    Runner(folder, Lend(8, 16, ("owner",)), tools, say=lambda line: None)
    state = folder.state("owner", "killed")
    assert state["state"] == "queued" and state["attempts"][0]["end"] == "runner stopped"


def test_what_cannot_be_met_here_or_by_this_caller_fails_with_the_reason(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("win", ["/usr/bin/true"], requires={"platform": "windows-x86_64"}))
    desk.submit("owner", job("big", ["/usr/bin/true"], resources={"threads": 1, "memory_gib": 40, "max_minutes": 1}))
    desk.submit("stranger", job("s", ["/usr/bin/true"]))
    runner.step()
    assert folder.state("owner", "win")["waiting"] == "waiting for a windows-x86_64 machine to connect"  # another machine may come
    assert "40 GiB asked" in folder.state("owner", "big")["detail"]
    assert folder.state("stranger", "s")["reason"] == "refused"


def test_a_job_waits_for_memory_to_be_free(place):
    folder, desk, runner, tools, tmp = place
    tools.free = 0.5
    desk.submit("owner", job("w", ["/usr/bin/true"]))
    runner.step()
    assert "waiting for 1 GiB" in folder.state("owner", "w")["waiting"]
    tools.free = 8
    assert drive(runner, folder, "owner", "w")["state"] == "done"


def test_an_output_larger_than_allowed_fails_and_a_group_keeps_its_threads(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("large", ["/bin/sh", "-c", "head -c 500 /dev/zero > \"$0\"", "{out:o}"], outputs={"o": {"max_bytes": 100}}))
    assert drive(runner, folder, "owner", "large")["reason"] == "output_too_large"
    desk.submit("owner", job("g1", ["/usr/bin/true"], group="grp"))
    drive(runner, folder, "owner", "g1")
    desk.submit("owner", job("g2", ["/usr/bin/true"], group="grp", resources={"threads": 4, "memory_gib": 1, "max_minutes": 1}))
    state = drive(runner, folder, "owner", "g2")
    assert state["reason"] == "cannot_meet" and "group grp" in state["detail"]


def test_a_batch_is_looked_at_together_and_does_not_lock_what_its_jobs_run_with(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("b1", ["/usr/bin/true"], batch="scores"))
    desk.submit("owner", job("b2", ["/usr/bin/true"], batch="scores", resources={"threads": 4, "memory_gib": 1, "max_minutes": 1}))
    assert {s["key"] for s in desk.status("owner", "scores")} == {"b1", "b2"}  # handed in, not yet taken
    assert drive(runner, folder, "owner", "b1")["state"] == "done"
    assert drive(runner, folder, "owner", "b2")["state"] == "done"  # other threads: a batch is not a group
    assert {(s["key"], s["state"], s["batch"]) for s in desk.status("owner", "scores")} == {("b1", "done", "scores"), ("b2", "done", "scores")}
    assert {j["job_id"]: j["batch"] for j in desk.listed("owner")} == {"b1": "scores", "b2": "scores"}
    with pytest.raises(Refused, match="batch"):
        read(job("b3", ["x"], batch="no spaces"), NOW)


def test_a_second_job_of_a_group_waits_until_the_first_has_settled_what_the_group_runs_with(place):
    from fjotur.job.run import _Attempt

    folder, desk, runner, tools, tmp = place
    first = _Attempt("owner", "g1", read(job("g1", ["/usr/bin/true"], group="grp"), NOW))  # started, engine not yet told
    runner.here[first.id] = first
    desk.submit("owner", job("g2", ["/usr/bin/true"], group="grp"))
    runner.take_requests()
    assert runner._waiting("owner", "g2", read(job("g2", ["/usr/bin/true"], group="grp"), NOW)) == \
        "waiting for the first job of group grp to settle what the group runs with"
    runner._group_check("owner", first.job)({"platform": "macos-arm64", "processor": "Test CPU", "threads": 2, "named": None})
    assert runner._waiting("owner", "g2", read(job("g2", ["/usr/bin/true"], group="grp"), NOW)) is None


def test_several_jobs_run_here_at_once_as_the_threads_and_memory_lent_have_room_for(place):
    folder, desk, runner, tools, tmp = place
    seconds = f"20.{os.getpid()}"
    for key, memory in (("m1", 6), ("m2", 6), ("m3", 6)):
        desk.submit("owner", job(key, ["/bin/sleep", seconds], resources={"threads": 2, "memory_gib": memory, "max_minutes": 1}))
    end = time.monotonic() + 30
    while len(runner.here) < 2 and time.monotonic() < end:
        runner.step()
        time.sleep(0.05)
    for _ in range(3):
        runner.step()
        time.sleep(0.05)
    while [folder.state("owner", k)["state"] for k in ("m1", "m2")] != ["running", "running"] and time.monotonic() < end:
        runner.step()  # each is written running by its own attempt's thread
        time.sleep(0.05)
    assert len(runner.here) == 2  # 16 GiB lent, 6 a job: the third waits
    assert [folder.state("owner", k)["state"] for k in ("m1", "m2", "m3")] == ["running", "running", "queued"]
    assert folder.state("owner", "m3")["waiting"] == "waiting for 6 GiB (4 of the 16 GiB lent are not given out)"
    for key in ("m1", "m2", "m3"):
        desk.cancel("owner", key)
    for key in ("m1", "m2", "m3"):
        assert drive(runner, folder, "owner", key)["state"] == "cancelled"


def test_a_folder_output_and_an_unpacked_input(place):
    folder, desk, runner, tools, tmp = place
    (tmp / "code").mkdir()
    (tmp / "code" / "a.txt").write_text("hi")
    shutil.make_archive(str(tmp / "code"), "tar", tmp, "code")
    blob = (tmp / "code.tar").read_bytes()
    desk.submit("owner", job("dir", ["/bin/cp", "-R", "{in:code}/code", "{out:model}/copied"],
                             inputs={"code": {"path": str(tmp / "code.tar"), "sha256": sha(blob), "unpack": True}},
                             outputs={"model": {"max_bytes": 1000, "directory": True, "return": True}}))
    state = drive(runner, folder, "owner", "dir")
    assert state["state"] == "done", state
    assert (pathlib.Path(state["outputs"]["model"]["path"]) / "copied" / "a.txt").read_text() == "hi"


def test_the_command_line_answers_in_json_and_names_the_caller_brunna_gives(place, tmp_path):
    folder, desk, runner, tools, tmp = place
    spec = tmp / "j.json"
    spec.write_text(json.dumps(job("cli", ["/usr/bin/true"])))
    out = io.StringIO()
    assert main(["submit", str(spec), "--folder", str(folder.root), "--caller-from", "brunna"], environ={"BRUNNA_CALLER": "research-project"}, out=out) == 0
    assert json.loads(out.getvalue())["job"] == "research-project/cli"
    out = io.StringIO()
    assert main(["status", "nothing", "--folder", str(folder.root)], environ={}, out=out) == 2
    assert json.loads(out.getvalue())["refused"] == "refused"
    drive(runner, folder, "research-project", "cli")
    out = io.StringIO()
    main(["result", "cli", "--folder", str(folder.root), "--caller-from", "brunna"], environ={"BRUNNA_CALLER": "research-project"}, out=out)
    assert json.loads(out.getvalue())["state"] == "done"


def test_the_jobs_folder_comes_from_jobs_toml_where_it_runs(tmp_path):
    from fjotur.job.__main__ import folder_from

    assert folder_from(None, tmp_path) == pathlib.Path("~/services/fjotur/jobs").expanduser()
    (tmp_path / "jobs.toml").write_text('folder = "/somewhere/jobs"\n')
    assert folder_from(None, tmp_path) == pathlib.Path("/somewhere/jobs")
    assert folder_from("/given", tmp_path) == pathlib.Path("/given")


def test_names_that_would_leave_the_folder_are_refused_everywhere(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("mine", ["/usr/bin/true"]))
    drive(runner, folder, "owner", "mine")
    for which in ("..", ".", "../owner/mine", ".hidden"):
        with pytest.raises(Refused):
            desk.status("research-project", which)
        with pytest.raises(Refused):
            desk.result("research-project", which)
        with pytest.raises(Refused):
            desk.cancel("research-project", which)
    with pytest.raises(Refused):
        read(job("..", ["x"]), NOW)


def test_two_jobs_under_one_key_in_one_batch_are_refused_not_one_dropped(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("twice", ["/usr/bin/true"]))
    assert desk.submit("owner", job("twice", ["/usr/bin/true"]))["state"] == "received"  # the same job: one
    with pytest.raises(Refused, match="other content"):
        desk.submit("owner", job("twice", ["/usr/bin/false"]))


def test_a_command_left_by_a_runner_that_was_killed_is_ended_before_the_job_starts_again(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("orphan", ["/usr/bin/true"]))
    runner.take_requests()
    left = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
    try:
        runner._write("owner", "orphan", state="running",
                      attempts=[{"device": "test", "started": "x", "end": None, "pgid": left.pid, "began": tools.started_at(left.pid)}])
        Runner(folder, Lend(8, 16, ("owner",)), tools, say=lambda line: None)
        assert left.wait(timeout=10) is not None  # ended
        assert folder.state("owner", "orphan")["state"] == "queued"
    finally:
        if left.poll() is None:
            left.kill()


def test_a_group_given_a_pid_again_is_not_ended(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("reused", ["/usr/bin/true"]))
    runner.take_requests()
    other = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
    try:
        runner._write("owner", "reused", state="running",
                      attempts=[{"device": "test", "started": "x", "end": None, "pgid": other.pid, "began": "Mon Jan  1 00:00:00 2001"}])
        Runner(folder, Lend(8, 16, ("owner",)), tools, say=lambda line: None)
        assert other.poll() is None  # began at another time: not the attempt's
    finally:
        other.kill()
        other.wait()


def test_the_mcp_tools_are_the_command_lines_actions_one_for_one(place):
    import io as _io

    from fjotur.job import mcp
    from fjotur.job.__main__ import main as cli

    folder, desk, runner, tools, tmp = place
    actions = {t["action"] for t in mcp.TOOLS}
    assert actions == {"submit", "status", "result", "cancel", "format", "hash", "room"}
    for action in actions:  # every tool is a command line action
        assert cli([action, "x", "--folder", str(folder.root)], environ={}, out=_io.StringIO()) in (0, 2)
    lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
             json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
             json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
             json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "submit_job", "arguments": {"job": job("m", ["/usr/bin/true"])}}}),
             json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "job_status", "arguments": {"which": "nothing"}}})]
    out = _io.StringIO()
    (tmp / "jobs.toml").write_text(f'folder = "{folder.root}"\n')
    mcp.main(lines, out, environ={"BRUNNA_CALLER": "research-project"}, cwd=tmp, caller_from="brunna")
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4]  # the notification is not answered
    assert {t["name"] for t in replies[1]["result"]["tools"]} == {"submit_job", "job_status", "job_result", "cancel_job", "job_format", "hash_path", "job_room"}
    assert json.loads(replies[2]["result"]["content"][0]["text"])["job"] == "research-project/m"
    assert replies[3]["result"]["isError"] is True


def test_through_brunna_a_caller_it_does_not_name_is_refused_not_taken_for_the_owner(place):
    folder, desk, runner, tools, tmp = place
    spec = tmp / "j.json"
    spec.write_text(json.dumps(job("nobody", ["/usr/bin/true"])))
    out = io.StringIO()
    assert main(["submit", str(spec), "--folder", str(folder.root), "--caller-from", "brunna"], environ={}, out=out) == 2
    assert "not known" in json.loads(out.getvalue())["detail"]
    assert not folder.pending()
    out = io.StringIO()
    assert main(["submit", str(spec), "--folder", str(folder.root)], environ={"BRUNNA_CALLER": "research-project"}, out=out) == 0
    assert json.loads(out.getvalue())["job"] == "owner/nobody"  # by hand on this machine: its owner, whatever brunna would say


def test_while_the_owner_uses_this_machine_no_job_starts_here_and_one_running_steps_aside_uncounted(place):
    folder, desk, runner, tools, tmp = place
    why = {"now": None}
    runner.held = lambda: why["now"]
    desk.submit("owner", job("busy", ["/bin/sleep", "30"]))
    drive(runner, folder, "owner", "busy", until=("running",))
    why["now"] = "the owner is using this machine (input 3 s ago)"
    state = drive(runner, folder, "owner", "busy", until=("queued",))
    assert state["attempts"][-1]["end"] == "yielded"
    for _ in range(5):  # held: it stays in the line, saying why
        runner.step()
        time.sleep(0.05)
    state = folder.state("owner", "busy")
    assert state["state"] == "queued" and len(state["attempts"]) == 1
    assert state["waiting"] == ("waiting for this machine's owner to be done: the owner is using this machine (input 3 s ago); "
                                "its last attempt was stopped part way (the machine's owner took it back) and it is tried again by itself")
    why["now"] = None
    state = drive(runner, folder, "owner", "busy", until=("running",))
    assert len(state["attempts"]) == 2  # started again once let go; the yield did not count against it
    desk.cancel("owner", "busy")
    drive(runner, folder, "owner", "busy")



def test_a_job_starts_here_only_into_the_room_the_host_says_and_is_stopped_uncounted_when_the_host_asks(place):
    from fjotur.job.host_memory import HostMemory

    folder, desk, runner, tools, tmp = place
    lines = []
    runner.say = lines.append
    runner.memory = memory = HostMemory()
    memory.take(json.dumps({"seq": 1, "room_gib": 0.5, "take_new": True}))
    desk.submit("owner", job("roomy", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 1, "max_minutes": 5}))
    for _ in range(3):
        runner.step()
        time.sleep(0.05)
    assert folder.state("owner", "roomy")["waiting"].startswith("waiting for 1 GiB of memory to be free (0.5 GiB is): other programs")
    memory.take(json.dumps({"seq": 2, "room_gib": 0, "take_new": False, "why": "the system says memory is warn"}))
    runner.step()
    assert folder.state("owner", "roomy")["waiting"] == "waiting: this machine is short of memory: the system says memory is warn"
    memory.take(json.dumps({"seq": 3, "room_gib": 4, "take_new": True}))
    drive(runner, folder, "owner", "roomy", until=("running",))
    end = time.monotonic() + 10  # running is written before its command has begun: a stop for memory takes one begun
    while not folder.state("owner", "roomy")["attempts"][-1].get("pgid") and time.monotonic() < end:
        time.sleep(0.02)
    attempt = folder.state("owner", "roomy")["attempts"][-1]["id"]
    memory.take(json.dumps({"seq": 4, "room_gib": 0, "take_new": False, "why": "x",
                            "stop": {"id": 7, "all": False, "why": "the system says memory is warn (at 12:00:05: numbers)"}}))
    state = drive(runner, folder, "owner", "roomy", until=("queued",))
    assert state["attempts"][-1]["end"] == "memory"  # back in the line: said as such, then as what it waits for
    assert state["attempts"][-1]["room_gib"] == 4.0  # what jobs here could have as it started
    assert state["attempts"][-1]["why"].startswith(
        "this machine's owner needed the memory back: the system says memory is warn (at 12:00:05: numbers)")
    assert any(line.startswith("JOB owner/roomy RUNNING on ") and line.endswith("; 4.0 GiB room for jobs, 1 asked)") for line in lines)
    for _ in range(5):
        runner.step()
        time.sleep(0.05)
    assert f"MEMORY STOPPED 7 {attempt}" in lines
    memory.take(json.dumps({"seq": 5, "room_gib": 0, "take_new": False, "why": "x", "stop": {"id": 8, "all": False}}))
    runner.step()
    assert lines[-1] == "MEMORY STOPPED 8 none"  # nothing runs here now
    memory.take(json.dumps({"seq": 6, "room_gib": 4, "take_new": True}))
    for _ in range(5):
        runner.step()
        time.sleep(0.05)
    state = folder.state("owner", "roomy")
    assert state["state"] == "queued" and state["waiting"].startswith("to start again from ")  # not at once: it waits
    runner.clock = lambda: now_utc() + datetime.timedelta(seconds=301)
    state = drive(runner, folder, "owner", "roomy", until=("running",))
    assert len(state["attempts"]) == 2  # started again; the stop did not count against it
    desk.cancel("owner", "roomy")
    drive(runner, folder, "owner", "roomy")


def test_a_job_stopped_for_memory_waits_longer_each_time_and_is_not_started_again_after_the_fourth_stop(place):
    from fjotur.job.host_memory import HostMemory
    from fjotur.job.run import MEMORY_WAITS_S, MOST_MEMORY_STOPS

    folder, desk, runner, tools, tmp = place
    ahead = [0.0]
    runner.clock = lambda: now_utc() + datetime.timedelta(seconds=ahead[0])
    runner.memory = memory = HostMemory()
    seq = iter(range(1, 100))
    memory.take(json.dumps({"seq": next(seq), "room_gib": 4, "take_new": True}))
    desk.submit("owner", job("big", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 1, "max_minutes": 5}))
    waits = []
    for stop in range(1, MOST_MEMORY_STOPS + 1):
        drive(runner, folder, "owner", "big", until=("running",))
        end = time.monotonic() + 10  # running is written before its command has begun: a stop for memory takes one begun
        while not folder.state("owner", "big")["attempts"][-1].get("pgid") and time.monotonic() < end:
            time.sleep(0.02)
        memory.take(json.dumps({"seq": next(seq), "room_gib": 0, "take_new": False, "why": "x", "stop": {"id": stop, "all": False}}))
        state = drive(runner, folder, "owner", "big", until=("queued", "failed"))
        if state["state"] == "failed":
            break
        memory.take(json.dumps({"seq": next(seq), "room_gib": 4, "take_new": True}))
        after = datetime.datetime.fromisoformat(state["not_before"])
        waits.append(round((after - runner.clock()).total_seconds() / 60))
        ahead[0] += 30
        for _ in range(3):
            runner.step()
            time.sleep(0.05)
        assert folder.state("owner", "big")["state"] == "queued"  # half a minute on, it still waits
        ahead[0] = (after - now_utc()).total_seconds() + 1
    assert waits == [round(w / 60) for w in MEMORY_WAITS_S]
    assert state["state"] == "failed" and state["reason"] == "memory"
    assert state["detail"].startswith(f"stopped {MOST_MEMORY_STOPS} times because the machine it ran on needed its memory back")
    assert len(state["attempts"]) == MOST_MEMORY_STOPS


def test_a_job_starts_here_only_where_its_threads_fit_beside_other_work(place):
    folder, desk, runner, tools, tmp = place
    tools.loads = (11.6, 11.0, 14)
    desk.submit("owner", job("crowded", ["/usr/bin/true"], resources={"threads": 4, "memory_gib": 1, "max_minutes": 1}))
    for _ in range(3):
        runner.step()
        time.sleep(0.05)
    state = folder.state("owner", "crowded")
    assert state["state"] == "queued"
    assert state["waiting"] == "waiting for this machine to be less busy: other work keeps a load of 12, this job asks 4 threads, it has 14 cores"
    tools.loads = (9.0, 11.0, 14)  # room for four threads now
    assert drive(runner, folder, "owner", "crowded")["state"] == "done"


def test_a_job_waiting_for_a_busy_machine_still_ends_at_its_deadline(place):
    folder, desk, runner, tools, tmp = place
    tools.loads = (14.0, 14.0, 14)
    deadline = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=1, seconds=1)).isoformat()
    desk.submit("owner", job("late", ["/usr/bin/true"], deadline=deadline))
    state = drive(runner, folder, "owner", "late", seconds=10)
    assert state["state"] == "failed" and state["reason"] == "cannot_meet" and "deadline" in state["detail"]


def test_a_running_job_is_not_stopped_when_other_work_fills_the_machine_only_slowed(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("crowded-out", ["/bin/sleep", "30"]))
    drive(runner, folder, "owner", "crowded-out", until=("running",))
    tools.loads = (20.0, 17.0, 14)  # without this job's two threads, 15 over five minutes: more than the 14 cores
    desk.submit("owner", job("after", ["/bin/sleep", "30"]))
    for _ in range(5):
        runner.step()
        time.sleep(0.05)
    state = folder.state("owner", "crowded-out")
    assert state["state"] == "running" and len(state["attempts"]) == 1  # it goes on, only slower
    assert folder.state("owner", "after")["waiting"].startswith("waiting for this machine to be less busy")  # none starts
    tools.loads = (1.0, 1.0, 14)
    desk.cancel("owner", "crowded-out")
    desk.cancel("owner", "after")
    drive(runner, folder, "owner", "crowded-out")


def test_where_the_load_cannot_be_told_jobs_run_and_it_is_said_once(tmp_path):
    lines = []
    tools = Tools()
    tools.load = lambda: None
    folder = Folder(tmp_path / "jobs")
    runner = Runner(folder, Lend(8, 16, ("owner",)), tools, say=lines.append, every=0.05)
    Desk(folder).submit("owner", job("blind", ["/usr/bin/true"]))
    assert drive(runner, folder, "owner", "blind")["state"] == "done"
    assert sum(line.startswith("LOAD cannot be told") for line in lines) == 1


def test_letters_about_jobs_are_sent_as_the_project_brunna_knows_and_the_manifest_says_the_same(monkeypatch):
    import re

    from fjotur.job import here
    from fjotur.job.callers import BRUNNA_PROJECT

    sent = []
    monkeypatch.setattr(here, "_say", lambda words, **kw: sent.append(words) or "")
    here.PosixTools("m").notify("research-project", "info", "done")
    assert sent[0][sent[0].index("--from") + 1] == BRUNNA_PROJECT
    manifest = (pathlib.Path(__file__).parents[1] / "brunna-service.yaml").read_text(encoding="utf-8")
    assert re.search(r"^name:\s*(\S+)", manifest, re.M).group(1) == BRUNNA_PROJECT  # they move together, or letters go to no one


def test_an_idle_runner_reads_only_the_jobs_still_open_not_every_job_ever_handed_in(place, monkeypatch):
    import fjotur.job.run as run_module

    folder, desk, runner, tools, tmp = place
    for n in range(3):
        desk.submit("owner", job(f"old-{n}", ["/usr/bin/true"]))
        assert drive(runner, folder, "owner", f"old-{n}")["state"] == "done"
    read = []
    real = run_module.read_json
    monkeypatch.setattr(run_module, "read_json", lambda path: read.append(path) or real(path))
    for _ in range(5):
        runner.step()
    assert not [p for p in read if p.name == "state.json"]  # nothing open: no state is read again
    desk.submit("owner", job("new", ["/usr/bin/true"]))
    assert drive(runner, folder, "owner", "new")["state"] == "done"  # a job handed in now is still taken


def _code(tmp, files: dict, name="code") -> tuple[pathlib.Path, str]:
    """A tar of a project folder ``proj`` holding ``files``, unpacked by a job into in/<name>/proj."""
    root = tmp / f"{name}-src"
    shutil.rmtree(root, ignore_errors=True)
    for path, text in files.items():
        (root / "proj" / path).parent.mkdir(parents=True, exist_ok=True)
        (root / "proj" / path).write_text(text)
    shutil.make_archive(str(tmp / name), "tar", root, "proj")
    return tmp / f"{name}.tar", sha((tmp / f"{name}.tar").read_bytes())


def test_a_command_runs_where_its_workdir_says_and_its_placeholders_are_paths_from_there(place):
    folder, desk, runner, tools, tmp = place
    tar, digest = _code(tmp, {"experiments/e1b/conf.txt": "threshold 3\n"})
    desk.submit("owner", job("wd", ["/bin/sh", "-c", "cat conf.txt > \"$0\"; echo \"$0\" >> \"$0\"", "{out:o}"],
                             inputs={"code": {"path": str(tar), "sha256": digest, "unpack": True}},
                             workdir="in/code/proj/experiments/e1b", outputs={"o": {"max_bytes": 1000}}))
    state = drive(runner, folder, "owner", "wd")
    assert state["state"] == "done", state
    assert pathlib.Path(state["outputs"]["o"]["path"]).read_text() == "threshold 3\n../../../../../out/o\n"
    for bad in ("in/code/../x", "in/nope/x", "/abs", "in/plain/x", "in/code/proj//x"):
        with pytest.raises(Refused, match="workdir"):
            read(job("bad", ["x"], workdir=bad, inputs={"code": {"path": str(tar), "sha256": digest, "unpack": True},
                                                       "plain": {"url": "https://example.org/x.tar", "sha256": digest}}), NOW)
    # An input by path may be a folder, which is told only when the job runs: a file there is no place to run in.
    desk.submit("owner", job("wd-file", ["/usr/bin/true"], inputs={"plain": {"path": str(tar), "sha256": digest}}, workdir="in/plain"))
    state = drive(runner, folder, "owner", "wd-file")
    assert state["state"] == "failed" and "not a folder in the inputs given" in state["detail"]


class Building(Tools):
    """The environments made up: what is built, and for which code, is what is looked at."""

    def __init__(self):
        super().__init__()
        self.built = []

    def build_environment(self, python, folder):
        (folder / ".venv" / "bin").mkdir(parents=True)
        self.built.append(("shared", folder.name))
        return folder / ".venv" / "bin"

    def build_project(self, shared, project, folder):
        (folder / ".venv" / "bin").mkdir(parents=True)
        self.built.append(("project", (project / "VERSION").read_text()))
        return folder / ".venv" / "bin"

    def packages(self, bin_folder):
        return {"python_version": "3.12.0", "packages": {"proj" if "projects" in str(bin_folder) else "numpy": "1"}}


def test_the_project_is_installed_in_a_layer_of_its_own_built_once_for_each_code(tmp_path):
    folder = Folder(tmp_path / "jobs")
    tools = Building()
    runner = Runner(folder, Lend(8, 16, ("owner",)), tools, say=lambda line: None, every=0.05)
    desk = Desk(folder)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='proj'\n")
    (tmp_path / "uv.lock").write_text("version = 1\n")
    environment = {"python": "3.12", "project": "in/code/proj",
                   "pyproject": {"path": str(tmp_path / "pyproject.toml"), "sha256": sha((tmp_path / "pyproject.toml").read_bytes())},
                   "lock": {"path": str(tmp_path / "uv.lock"), "sha256": sha((tmp_path / "uv.lock").read_bytes())}}

    def run(key, version):
        tar, digest = _code(tmp_path, {"VERSION": version}, name=f"code-{version}") if not (tmp_path / f"code-{version}.tar").exists() \
            else (tmp_path / f"code-{version}.tar", sha((tmp_path / f"code-{version}.tar").read_bytes()))  # the same tar: the same code
        desk.submit("owner", job(key, ["/bin/sh", "-c", "echo \"$PATH\" > \"$0\"; echo \"$VIRTUAL_ENV\" >> \"$0\"", "{out:o}"],
                                 inputs={"code": {"path": str(tar), "sha256": digest, "unpack": True}}, environment=environment,
                                 outputs={"o": {"max_bytes": 4000}}))
        return drive(runner, folder, "owner", key)

    first = run("p1", "1")
    assert first["state"] == "done", first
    path, venv = pathlib.Path(first["outputs"]["o"]["path"]).read_text().splitlines()
    bins = path.split(":")
    assert "/projects/" in bins[0] and "/environments/" in bins[1] and venv.endswith("/.venv") and "/projects/" in venv
    assert first["engine"]["environment"]["packages"] == {"numpy": "1", "proj": "1"}
    seen = desk.status("owner", "p1")[0]  # a summary: how many packages, not each
    assert "packages" not in seen["engine"]["environment"] and seen["engine"]["environment"]["packages_left_out"].startswith("2 packages")
    assert desk.status("owner", "p1", full=True)[0]["engine"]["environment"]["packages"] == {"numpy": "1", "proj": "1"}
    assert run("p2", "1")["state"] == "done"  # the same code: nothing built again
    assert run("p3", "2")["state"] == "done"  # other code, the same lock: its own layer, the shared one kept
    assert tools.built == [("shared", tools.built[0][1]), ("project", "1"), ("project", "2")]


def test_an_input_may_keep_its_own_file_name_and_its_placeholder_is_that_file(place):
    folder, desk, runner, tools, tmp = place
    (tmp / "s1.h5ad").write_bytes(b"cells")
    desk.submit("owner", job("kept", ["/bin/sh", "-c", "basename \"$0\" > \"$1\"; cat \"$0\" >> \"$1\"", "{in:each}", "{out:o}"],
                             inputs={"each": {"path": str(tmp / "s1.h5ad"), "sha256": sha(b"cells"), "file_name": "s1.h5ad"}},
                             outputs={"o": {"max_bytes": 100}}))
    state = drive(runner, folder, "owner", "kept")
    assert state["state"] == "done", state
    assert pathlib.Path(state["outputs"]["o"]["path"]).read_text() == "s1.h5ad\ncells"
    assert state["command"][3] == "in/each/s1.h5ad"
    for bad in ("../x", "a/b", ".hidden", ""):
        with pytest.raises(Refused, match="file_name"):
            read(job("b", ["x"], inputs={"each": {"path": "/x", "sha256": "0" * 64, "file_name": bad}}), NOW)


def test_a_command_over_before_it_was_ever_measured_still_has_its_peak_memory(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("short", ["/usr/bin/python3", "-c", "x = bytearray(150 * 2**20)"]))
    state = drive(runner, folder, "owner", "short")
    assert state["state"] == "done", state
    # Linux counts what started a command as the command's too (``PosixTools.finished``): here that is the tests' own process.
    starter = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 if sys.platform == "linux" else 0.0
    assert 0.14 < state["peak_memory_gib"] < max(0.5, starter + 0.1)


@pytest.mark.skipif(os.uname().sysname != "Darwin", reason="macOS counts a process's memory its own way")
def test_on_a_mac_a_commands_memory_counts_what_it_holds_in_every_process_of_its_group():
    from fjotur.job.here import footprint

    # A process that holds 300 MiB, and a child of it that holds 200 MiB more: both are the command's.
    code = ("import subprocess, sys, time; held = bytearray(300 * 2**20); held[::4096] = b'x' * len(held[::4096]); "
            "child = subprocess.Popen([sys.executable, '-c', \"import time; b = bytearray(200 * 2**20); b[::4096] = b'y' * len(b[::4096]); print('ok', flush=True); time.sleep(30)\"]); "
            "time.sleep(30)")
    process = subprocess.Popen([os.sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE)
    tools = MacTools("test")
    try:
        assert process.stdout.readline().strip() == b"ok"
        time.sleep(0.3)
        assert len(tools.group(process.pid)) == 2
        assert 0.45 < tools.memory_gib(process) < 0.7
    finally:
        tools.end(process)
    assert footprint(process.pid) == 0  # gone: nothing held


DAY = 24 * 3600


def _pack(folder, text, age_s):
    data = text.encode()
    path = folder.blobs / f"{sha(data)}.tgz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (time.time() - age_s,) * 2)
    return path, sha(data)


def test_a_pack_is_let_go_a_week_after_no_open_job_names_it_and_nothing_outside_the_blobs_folder_is(place):
    folder, desk, runner, tools, tmp = place
    ended, ended_sha = _pack(folder, "ended", 0)
    own = tmp / "own.txt"
    own.write_text("the caller's own")
    desk.submit("owner", job("ended", ["/usr/bin/true"], inputs={"a": {"path": str(ended), "sha256": ended_sha},
                                                                 "b": {"path": str(own), "sha256": sha(b"the caller's own")}}))
    assert drive(runner, folder, "owner", "ended")["state"] == "done"
    for path in (ended, own):
        os.utime(path, (time.time() - 8 * DAY,) * 2)
    queued, queued_sha = _pack(folder, "queued", 8 * DAY)
    tools.free = 0.5
    desk.submit("owner", job("queued", ["/usr/bin/true"], inputs={"a": {"path": str(queued), "sha256": queued_sha}}))
    runner.step()
    assert folder.state("owner", "queued")["state"] == "queued"
    waiting, waiting_sha = _pack(folder, "not taken in yet", 8 * DAY)
    desk.submit("owner", job("waiting", ["/usr/bin/true"], inputs={"a": {"path": str(waiting), "sha256": waiting_sha}}))
    fresh, _ = _pack(folder, "handed in this week", 6 * DAY)
    stale = folder.blobs / ".packing-0000.tgz"  # left by a hand-in that was stopped while it packed
    stale.write_bytes(b"half")
    os.utime(stale, (time.time() - 8 * DAY,) * 2)
    lines = []
    runner.say = lines.append
    runner.let_go_of_packs()
    assert not ended.exists() and not stale.exists()
    assert queued.exists() and waiting.exists() and fresh.exists() and own.exists()
    assert sorted(p.name for p in folder.blobs.iterdir()) == sorted(p.name for p in (queued, waiting, fresh))
    assert lines == ["PACKS let go: 2 no open job names (0 MiB); handed in by nobody: 1 (0 MiB), owner: 1 (0 MiB)"]  # whose and how much, not what
    tools.free = 8
    assert drive(runner, folder, "owner", "queued")["state"] == "done"  # what an open job names is still there


def test_the_packs_are_looked_at_when_the_runner_starts_and_then_once_an_hour(place):
    folder, desk, runner, tools, tmp = place
    now, looked = [1000.0], []
    runner.tick = lambda: now[0]
    runner.let_go_of_packs = lambda: looked.append(now[0])
    runner.step()
    now[0] += 3599
    runner.step()
    now[0] += 1
    runner.step()
    assert looked == [1000.0, 4600.0]


def test_a_job_naming_a_pack_that_was_let_go_fails_and_says_to_hand_it_in_again(place):
    folder, desk, runner, tools, tmp = place
    gone = folder.blobs / f"{'0' * 64}.tgz"
    desk.submit("owner", job("late", ["/usr/bin/true"], inputs={"a": {"path": str(gone), "sha256": "0" * 64, "unpack": True}}))
    state = drive(runner, folder, "owner", "late")
    assert state["state"] == "failed" and state["reason"] == "input_mismatch"
    assert "hand it in again" in state["detail"]


def test_a_job_asking_more_than_command_jobs_may_ever_have_here_is_refused_with_how_much_they_may(place):
    from fjotur.job.host_memory import HostMemory

    folder, desk, runner, tools, tmp = place
    runner.memory = memory = HostMemory()
    memory.take(json.dumps({"seq": 1, "room_gib": 2.7, "most_gib": 13.5, "take_new": True}))
    desk.submit("owner", job("fits", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 12, "max_minutes": 5}))
    desk.submit("owner", job("never", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 14, "max_minutes": 5}))
    for _ in range(3):
        runner.step()
        time.sleep(0.05)
    never = folder.state("owner", "never")
    assert never["state"] == "failed" and never["reason"] == "cannot_meet" and "at most 13.5 GiB" in never["detail"]
    fits = folder.state("owner", "fits")
    assert fits["state"] == "queued" and "starts by itself once they let go" in fits["waiting"]
    assert "up to 13.5 GiB" in fits["waiting"]
    desk.cancel("owner", "fits")
    drive(runner, folder, "owner", "fits")


def test_a_folder_given_by_path_is_read_where_it_is_and_the_job_never_changes_it(place):
    from fjotur.job.spec import hash_of

    folder, desk, runner, tools, tmp = place
    data = tmp / "cells"
    (data / "sub").mkdir(parents=True)
    (data / "a.txt").write_bytes(b"one\n")
    (data / "sub" / "b.txt").write_bytes(b"two\n")
    told = hash_of(str(data), files=True)
    assert told["directory"] and told["bytes"] == 8
    assert told["files"] == [{"path": "a.txt", "sha256": sha(b"one\n")}, {"path": "sub/b.txt", "sha256": sha(b"two\n")}]
    lines = f"a.txt\0{sha(b'one' + bytes([10]))}\nsub/b.txt\0{sha(b'two' + bytes([10]))}\n"
    assert told["sha256"] == sha(lines.encode())  # as the contract writes it, for a caller who hashes it itself
    # the command writes into its copy: the caller's folder stays as it was
    desk.submit("owner", job("touch", ["/bin/sh", "-c", "echo changed > {in:cells}/a.txt && cat {in:cells}/sub/b.txt > {out:b}"],
                             inputs={"cells": {"path": str(data), "sha256": told["sha256"]}}, outputs={"b": {"max_bytes": 100}}))
    state = drive(runner, folder, "owner", "touch")
    assert state["state"] == "done", state
    assert (data / "a.txt").read_bytes() == b"one\n" and pathlib.Path(state["outputs"]["b"]["path"]).read_bytes() == b"two\n"
    (data / "a.txt").write_bytes(b"other\n")  # the folder changed since its hash was given
    desk.submit("owner", job("late", ["/usr/bin/true"], inputs={"cells": {"path": str(data), "sha256": told["sha256"]}}))
    state = drive(runner, folder, "owner", "late")
    assert state["state"] == "failed" and state["reason"] == "input_mismatch", state


def test_a_job_with_a_folder_by_path_that_asks_for_another_platform_is_refused(place):
    folder, desk, runner, tools, tmp = place
    (tmp / "cells").mkdir()
    desk.submit("owner", job("far", ["/usr/bin/true"], inputs={"cells": {"path": str(tmp / "cells"), "sha256": "0" * 64}},
                             requires={"platform": "some-other-platform"}))
    state = drive(runner, folder, "owner", "far")
    assert state["state"] == "failed" and state["reason"] == "cannot_meet" and "runs only here" in state["detail"]


def test_hash_is_a_command_line_action_and_a_tool():
    import io as _io

    from fjotur import mcp
    from fjotur.job import mcp as job_mcp
    from fjotur.job.__main__ import main as cli

    out = _io.StringIO()
    assert cli(["hash", "/no/such/place"], environ={}, out=out) == 2 and "no file or folder" in out.getvalue()
    assert "hash_path" in {t["name"] for t in mcp.TOOLS} and "hash" in {t["action"] for t in job_mcp.TOOLS}


def test_each_attempt_keeps_its_own_peak_and_how_its_memory_grew(place, monkeypatch):
    monkeypatch.setattr("fjotur.job.execute.TRACE_EVERY_S", 0.3)
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("grows", ["/usr/bin/python3", "-c",
                                       "import time; a = bytearray(50 * 2**20); time.sleep(0.8); b = bytearray(150 * 2**20); time.sleep(0.8)"]))
    state = drive(runner, folder, "owner", "grows")
    assert state["state"] == "done", state
    attempt = state["attempts"][-1]
    assert attempt["peak_memory_gib"] == state["peak_memory_gib"] and attempt["peak_memory_gib"] > 0.15
    trace = attempt["memory"]
    assert len(trace) >= 3 and [at for at, _ in trace] == sorted(at for at, _ in trace)
    assert trace[0][1] < 0.15 < max(gib for _, gib in trace)  # it grew part way, and the record shows when


def test_an_attempt_the_runner_is_stopped_on_says_why(place):
    folder, desk, runner, tools, tmp = place
    runner.why_stopped = lambda: "its host stopped it (the host was restarted or stopped)"
    desk.submit("owner", job("long", ["/bin/sleep", "30"]))
    drive(runner, folder, "owner", "long", until=("running",))
    (folder.root / "stopping-why").write_text("deploying abc123 (bin/deploy.sh): the host was restarted for it")
    runner.stop()
    attempt = folder.state("owner", "long")["attempts"][-1]
    assert attempt["end"] == "runner stopped" and attempt["why"].startswith("deploying abc123")
    assert "peak_memory_gib" in attempt


def test_while_a_new_version_is_put_in_place_no_job_starts_and_says_why(place):
    folder, desk, runner, tools, tmp = place
    folder.root.mkdir(parents=True, exist_ok=True)
    (folder.root / "not-starting").write_text("a new version of fjotur is being put in place; jobs start again once it is up")
    desk.submit("owner", job("later", ["/usr/bin/true"]))
    for _ in range(4):
        runner.step()
        time.sleep(0.05)
    state = folder.state("owner", "later")
    assert state["waiting"].startswith("would start now, but no job starts here for now: a new version")
    assert "at the latest" in state["waiting"]
    desk.submit("owner", job("after-it", ["/usr/bin/true"], after=["later"]))
    for _ in range(4):
        runner.step()
        time.sleep(0.05)
    assert folder.state("owner", "after-it")["waiting"] == "waiting for later"  # what keeps it anyway, not the hold
    old = time.time() - 31 * 60  # one a deploy that died left behind is not heeded for ever
    os.utime(folder.root / "not-starting", (old, old))
    assert drive(runner, folder, "owner", "later")["state"] == "done"
    assert drive(runner, folder, "owner", "after-it")["state"] == "done"


def test_status_with_no_key_lists_what_runs_and_waits_here_every_callers_for_the_owner(place):
    from fjotur.job.__main__ import open_lines

    folder, desk, runner, tools, tmp = place
    desk.submit("research-project", job("long", ["/bin/sleep", "30"], resources={"threads": 8, "memory_gib": 2, "max_minutes": 5}))
    desk.submit("research-project", job("next", ["/bin/sleep", "30"], resources={"threads": 8, "memory_gib": 3, "max_minutes": 5}))
    drive(runner, folder, "research-project", "long", until=("running",))
    for _ in range(3):
        runner.step()
        time.sleep(0.05)
    runner._said_machines = -10.0  # said every five seconds: said now
    said = []
    runner.say = said.append
    runner.step()
    now = [json.loads(line[len("JOBS NOW "):]) for line in said if line.startswith("JOBS NOW ")]
    assert now and now[-1]["running"] == 1 and now[-1]["queued"] == 1 and now[-1]["memory_bytes"] >= 0  # for its host
    seen = desk.open_jobs("owner")
    queued = seen[1]
    assert queued["place"] == 1 and queued["caller"] == "research-project" and queued["key"] == "next"
    by = datetime.datetime.fromisoformat(queued["start_by"]) - datetime.datetime.now(datetime.timezone.utc)
    assert datetime.timedelta(minutes=4) < by <= datetime.timedelta(minutes=5)  # the running one's 5 minutes, less what it ran
    from fjotur.host.actions import HostActions

    actions = HostActions.__new__(HostActions)
    actions.job_desk = desk
    assert [j["key"] for j in actions.jobs()["jobs"]] == ["long", "next"]  # what the page's /api/jobs gives
    assert [(j["job"], j["state"], j["memory_gib"]) for j in seen] == [("research-project/long", "running", 2),
                                                                       ("research-project/next", "queued", 3)]
    lines = open_lines(seen)
    assert lines[0].startswith("research-project/long  running  2 GiB asked") and "waiting for 8 threads" in lines[1]
    assert desk.open_jobs("research-project") == seen  # a caller sees its own
    out = io.StringIO()
    assert main(["status", "--folder", str(folder.root)], environ={}, out=out) == 0 and "research-project/next  queued" in out.getvalue()
    for key in ("long", "next"):
        desk.cancel("research-project", key)
        drive(runner, folder, "research-project", key)
    assert open_lines(desk.open_jobs("owner")) == ["no command job is running or queued here"]


def test_run_hands_in_this_folder_and_a_command_as_a_job_with_no_file_to_write(place):
    folder, desk, runner, tools, tmp = place
    project = tmp / "project"
    project.mkdir()
    (project / "data.txt").write_text("from the folder\n")
    out = io.StringIO()
    argv = ["run", "--folder", str(folder.root), "--memory", "1", "--key", "here-run", "--out", "res", "--",
            "/bin/sh", "-c", "cat data.txt > {out:res}/x && echo changed > data.txt"]
    assert main(argv, environ={}, out=out, cwd=project) == 0 and "status here-run" in out.getvalue()
    state = drive(runner, folder, "owner", "here-run")
    assert state["state"] == "done", state
    result = desk.result("owner", "here-run")
    assert (pathlib.Path(result["outputs"]["res"]["path"]) / "x").read_text() == "from the folder\n"
    assert (project / "data.txt").read_text() == "from the folder\n"  # the command changed its own copy only
    out = io.StringIO()
    assert main(["run", "--folder", str(folder.root), "--memory", "1"], environ={}, out=out, cwd=project) == 2
    assert "after --" in out.getvalue()


def test_a_stopped_job_is_asked_first_and_finds_its_checkpoint_when_tried_again(place):
    folder, desk, runner, tools, tmp = place
    script = ('trap \'echo saved > "$FJOTUR_CHECKPOINT/s"; exit 0\' TERM; '
              'if [ -f "$FJOTUR_CHECKPOINT/s" ]; then cat "$FJOTUR_CHECKPOINT/s" > "$0"; exit 0; fi; '
              'echo begun; sleep 30 & wait')
    desk.submit("owner", job("resumes", ["/bin/sh", "-c", script, "{out:o}"], outputs={"o": {"max_bytes": 100}},
                             resources={"threads": 1, "memory_gib": 1, "max_minutes": 1, "stop_grace_s": 10}))
    drive(runner, folder, "owner", "resumes", until=("running",))
    end = time.monotonic() + 10  # its trap is set before it says it has begun
    log = folder.job("owner", "resumes") / "log.txt"
    while not (log.exists() and "begun" in log.read_text()) and time.monotonic() < end:
        time.sleep(0.05)
    held = runner.held
    runner.held = lambda: "its owner is using it"  # stopped as a yield: asked with SIGTERM, given its grace to save
    state = drive(runner, folder, "owner", "resumes", until=("queued",))
    assert state["attempts"][-1]["end"] == "yielded"
    assert (folder.job("owner", "resumes") / "checkpoint" / "s").read_text() == "saved\n"  # kept for the next attempt
    runner.held = held
    state = drive(runner, folder, "owner", "resumes")
    assert state["state"] == "done" and len(state["attempts"]) == 2
    assert pathlib.Path(state["outputs"]["o"]["path"]).read_text() == "saved\n"  # it carried on from what it saved
    assert not (folder.job("owner", "resumes") / "checkpoint").exists()  # let go once the job has ended
    log = (folder.job("owner", "resumes") / "log.txt").read_text()
    assert log.count("--- attempt ") == 2 and "begun" in log


def test_a_job_may_ask_for_a_stop_grace_within_bounds():
    for grace in (0, 301, "60", True):
        with pytest.raises(Refused, match="stop_grace_s"):
            read(job("g", ["x"], resources={"threads": 1, "memory_gib": 1, "max_minutes": 1, "stop_grace_s": grace}), NOW)
    assert read(job("g", ["x"]), NOW).stop_grace_s == 60.0


def test_a_job_holding_more_than_it_asked_goes_on_warned_and_is_the_first_stopped_then_fails(place, monkeypatch):
    from fjotur.job.host_memory import HostMemory, victim

    assert victim([("a", 1.0, 3.0), ("b", 2.0, 1.0), ("c", 3.0, 2.0)], every=False, over=frozenset({"a"})) == ["a"]
    assert victim([("a", 1.0, 3.0), ("b", 2.0, 1.0), ("c", 3.0, 2.0)], every=False) == ["c"]  # the newest, as before
    folder, desk, runner, tools, tmp = place
    monkeypatch.setattr(tools, "memory_gib", lambda process: 1.5)  # past the 1 GiB it asks
    runner.memory = memory = HostMemory()
    memory.take(json.dumps({"seq": 1, "room_gib": 8, "take_new": True}))
    desk.submit("owner", job("greedy", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 1, "max_minutes": 5}))
    drive(runner, folder, "owner", "greedy", until=("running",))
    for _ in range(40):
        if folder.state("owner", "greedy").get("warning"):
            break
        runner.step()
        time.sleep(0.05)
    state = folder.state("owner", "greedy")
    assert state["state"] == "running" and state["warning"].startswith("holds 1.5 GiB, more than the 1 GiB it asked")
    assert "more than the 1 GiB it asked. It goes on" in (folder.job("owner", "greedy") / "log.txt").read_text()
    memory.take(json.dumps({"seq": 2, "room_gib": 0, "take_new": False, "why": "x", "stop": {"id": 3, "all": False}}))
    state = drive(runner, folder, "owner", "greedy")
    assert state["state"] == "failed" and state["reason"] == "memory" and "hand it in again asking for more" in state["detail"]
    assert state["attempts"][-1]["end"] == "memory" and "1.5 GiB, 1 GiB asked" in state["attempts"][-1]["why"]


def test_a_job_handed_in_again_with_replaces_takes_the_queued_ones_place_and_cancels_it(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("blocker", ["/bin/sleep", "30"], resources={"threads": 8, "memory_gib": 1, "max_minutes": 5}))
    drive(runner, folder, "owner", "blocker", until=("running",))
    desk.submit("owner", job("small", ["/usr/bin/true"], resources={"threads": 2, "memory_gib": 1, "max_minutes": 5}))
    desk.submit("owner", job("other", ["/usr/bin/true"]))
    for _ in range(3):
        runner.step()
        time.sleep(0.05)
    with pytest.raises(Refused, match="is running"):
        desk.submit("owner", job("x", ["/usr/bin/true"], replaces="blocker"))
    with pytest.raises(Refused, match="no job nope"):
        desk.submit("owner", job("y", ["/usr/bin/true"], replaces="nope"))
    first = folder.state("owner", "small")["received"]
    desk.submit("owner", job("bigger", ["/usr/bin/true"], resources={"threads": 2, "memory_gib": 3, "max_minutes": 5}, replaces="small"))
    runner.take_requests()
    old, new = folder.state("owner", "small"), folder.state("owner", "bigger")
    assert old["state"] == "cancelled" and old["reason"] == "replaced" and old["replaced_by"] == "bigger"
    assert new["state"] == "queued" and new["received"] == first  # its place in line, ahead of "other"
    with pytest.raises(Refused, match="has ended"):
        desk.submit("owner", job("z", ["/usr/bin/true"], replaces="small"))
    desk.cancel("owner", "blocker")
    assert drive(runner, folder, "owner", "bigger")["state"] == "done"
    drive(runner, folder, "owner", "other")


def test_where_whatever_memory_is_free_is_lent_a_job_is_still_held_to_the_most_command_jobs_may_have(place):
    from fjotur.job.host_memory import HostMemory

    folder, desk, runner, tools, tmp = place
    lines = []
    runner.say = lines.append
    runner.lend = dataclasses.replace(runner.lend, memory_gib=None)  # no amount of its own: what the host says is free
    runner.memory = memory = HostMemory()
    memory.take(json.dumps({"seq": 1, "room_gib": 2.7, "most_gib": 13.5, "take_new": True}))
    desk.submit("owner", job("never", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 14, "max_minutes": 5}))
    for _ in range(3):
        runner.step()
        time.sleep(0.05)
    never = folder.state("owner", "never")
    assert never["state"] == "failed" and never["reason"] == "cannot_meet" and "at most 13.5 GiB" in never["detail"]
    assert not [line for line in lines if "not taken" in line]


def test_room_says_now_usually_and_at_most_and_how_many_of_a_size_fit(place, monkeypatch):
    from fjotur.job.host_memory import HostMemory

    folder, desk, runner, tools, tmp = place
    runner.lend = dataclasses.replace(runner.lend, memory_gib=None)
    runner.memory = memory = HostMemory()
    memory.take(json.dumps({"seq": 1, "room_gib": 30, "most_gib": 48, "take_new": True}))
    with pytest.raises(Refused, match="has not said"):
        desk.room()
    runner._said_machines = -10.0
    runner.step()
    seen = desk.room(22)
    assert (seen["now_gib"], seen["usual_gib"], seen["most_gib"]) == (30, 30, 48)
    assert seen["fit"] == {"now": 1, "usual": 1, "most": 2} and seen["usual_of"] == 1
    monkeypatch.setattr(tools, "memory_gib", lambda process: 4.0)  # what the job's own thread measures it holding
    desk.submit("owner", job("held", ["/bin/sleep", "30"], resources={"threads": 1, "memory_gib": 10, "max_minutes": 5}))
    drive(runner, folder, "owner", "held", until=("running",))
    runner._here_attempt = next(iter(runner.here.values()))
    end = time.monotonic() + 10
    while runner._here_attempt.holding != 4.0 and time.monotonic() < end:
        time.sleep(0.02)
    memory.take(json.dumps({"seq": 2, "room_gib": 20, "most_gib": 48, "take_new": True}))
    said = runner.memory_said()
    # now: 20 of room less the 6 GiB the running job may still grow to; usually (as if none ran): 20 + the 4 it holds
    assert said["now_gib"] == 14 and said["most_gib"] == 48 and said["usual_gib"] == 30  # one sample a minute: still the first
    out = io.StringIO()
    assert main(["room", "--folder", str(folder.root), "--memory", "22"], environ={}, out=out) == 0 and '"usual": 1' in out.getvalue()
    desk.cancel("owner", "held")
    drive(runner, folder, "owner", "held")


def test_an_unpacked_input_is_unpacked_once_here_and_each_job_changes_only_its_own_copy(place):
    folder, desk, runner, tools, tmp = place
    (tmp / "code").mkdir()
    (tmp / "code" / "a.txt").write_text("hi")
    shutil.make_archive(str(tmp / "code"), "tar", tmp, "code")
    blob = (tmp / "code.tar").read_bytes()
    for key in ("one", "two"):
        desk.submit("owner", job(key, ["/bin/sh", "-c", f"echo {key} >> {{in:code}}/code/a.txt; cp {{in:code}}/code/a.txt {{out:seen}}"],
                                 inputs={"code": {"path": str(tmp / "code.tar"), "sha256": sha(blob), "unpack": True}},
                                 outputs={"seen": {"max_bytes": 1000, "return": True}}))
    for key in ("one", "two"):
        state = drive(runner, folder, "owner", key)
        assert state["state"] == "done", state
        assert pathlib.Path(state["outputs"]["seen"]["path"]).read_text() == f"hi{key}\n"
    unpacked = list((folder.cache / "unpacked").iterdir())
    assert [u.name for u in unpacked] == [sha(blob)] and (unpacked[0] / "code" / "a.txt").read_text() == "hi"


@pytest.mark.skipif(os.path.exists("/usr/bin/python") or not os.path.exists("/usr/bin/python3"),
                    reason="the system names python itself, or has no python3")
def test_a_command_with_no_environment_finds_python_where_the_system_has_only_python3(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("py", ["python", "-c", "open('{out:o}', 'w').write(str(6 * 7))"], outputs={"o": {"max_bytes": 100, "return": True}}))
    state = drive(runner, folder, "owner", "py")
    assert state["state"] == "done", state
    assert pathlib.Path(state["outputs"]["o"]["path"]).read_text() == "42"


def test_what_the_cache_keeps_goes_once_unused_for_a_week_unless_an_attempt_uses_it(tmp_path):
    from fjotur.job.execute import CACHE_KEPT_S, Execution

    now = [1_000_000_000.0]
    execution = Execution(Tools(), tmp_path, now=lambda: now[0])
    old, recent, in_use = tmp_path / "inputs" / "old", tmp_path / "environments" / "recent", tmp_path / "unpacked" / "in-use"
    for entry in (old, recent, in_use):
        entry.mkdir(parents=True)
    for entry in (old, in_use):
        os.utime(entry, (now[0] - CACHE_KEPT_S - 60,) * 2)
    os.utime(recent, (now[0] - 60,) * 2)
    held = []
    execution._use(in_use, held)
    os.utime(in_use, (now[0] - CACHE_KEPT_S - 60,) * 2)  # (as if it had been in use all week)
    assert execution.prune() == [old]
    assert recent.exists() and in_use.exists()
    assert execution.prune() == []  # at most once an hour
    execution._let_go(held)


def test_a_job_that_may_change_things_outside_is_not_run_again_once_its_command_had_begun(place):
    folder, desk, runner, tools, tmp = place
    desk.submit("owner", job("outside", ["/bin/sleep", "30"], effects="external"))
    drive(runner, folder, "owner", "outside", until=("running",))
    end = time.monotonic() + 10
    while not (folder.state("owner", "outside")["attempts"][-1].get("pgid")) and time.monotonic() < end:
        time.sleep(0.02)
    runner.stop()
    state = folder.state("owner", "outside")
    assert (state["state"], state["reason"]) == ("failed", "unknown"), state
    assert "effects: external" in state["detail"]
    with pytest.raises(Refused, match="effects"):
        read(job("x", ["/bin/true"], effects="sometimes"), NOW)
