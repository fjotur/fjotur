import hashlib
import json
import subprocess
import sys
import threading
import time

import pytest
import secrets

from fjotur.job.here import LinuxTools, MacTools
from fjotur.job.run import Lend, Runner
from fjotur.job.store import Desk, Folder
from fjotur.job.unit import ProgramUnit
from fjotur.job.units import UnitServer

SECRET = b"units-test-secret"
PART = 1000  # small, so that every file crosses in many parts


class Here(LinuxTools if sys.platform == "linux" else MacTools):
    def __init__(self, machine, platform="macos-arm64"):
        super().__init__(machine)
        self._platform, self.letters = platform, []

    def platform(self):
        return self._platform

    def load(self):
        return (0.0, 0.0, 16)  # made up: the machine running the tests may be busy

    def processor(self):
        return f"{self._platform} CPU"

    def notify(self, caller, kind, text):
        self.letters.append((caller, kind, text))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def job(key, command, **more):
    return {"v": 1, "kind": "command", "key": key, "command": command,
            "resources": {"threads": 2, "memory_gib": 1, "max_minutes": 1}, **more}


@pytest.fixture
def pool(tmp_path):
    from fjotur.transport import MeetingPoint, MeetingPointClient

    coordinator = b"this run's coordinator secret"
    point = MeetingPoint(SECRET, coordinators={"c:jobs": coordinator})
    folder = Folder(tmp_path / "mini")
    lines = []
    units = UnitServer(MeetingPointClient(point.address, coordinator, "c:jobs"), say=lines.append, every=0.1, part_bytes=PART)
    runner = Runner(folder, Lend(8, 16, ("owner", "research-project")), Here("mini"), say=lines.append, every=0.05, units=units)
    program = ProgramUnit("pc.programs", "pc", 8, 16, tmp_path / "pc", Here("pc", "linux-x86_64"), say=lines.append, part_bytes=PART)
    serving = threading.Thread(target=program.serve, args=(point.address, SECRET), daemon=True)
    serving.start()
    end = time.monotonic() + 10
    while not units.connected() and time.monotonic() < end:
        time.sleep(0.05)
    assert units.connected(), lines
    yield folder, Desk(folder), runner, program, units, tmp_path, lines
    program.ending.set()
    runner.stop()
    units.close()
    serving.join(10)
    point.close()


def drive(runner, folder, caller, key, until=("done", "failed", "cancelled"), seconds=60.0):  # a deadline: it ends when the state comes
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        runner.step()
        state = folder.state(caller, key)
        if state and state.get("state") in until:
            for attempt in [*runner.here.values(), *runner.remote.values()]:
                if attempt and attempt.thread and state["state"] in ("done", "failed", "cancelled"):
                    attempt.thread.join(5)
            return folder.state(caller, key)
        time.sleep(0.05)
    raise AssertionError(f"{key} is still {folder.state(caller, key)}")


def test_a_job_for_the_units_platform_runs_there_and_its_output_comes_back_checked(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    data = tmp / "cells.txt"
    data.write_bytes(b"cells\n")
    desk.submit("research-project", job("far", ["/bin/cp", "{in:data}", "{out:copy}"], requires={"platform": "linux-x86_64"},
                                    inputs={"data": {"path": str(data), "sha256": sha(b"cells\n")}},
                                    outputs={"copy": {"max_bytes": 100, "return": True}}))
    state = drive(runner, folder, "research-project", "far")
    assert state["state"] == "done", (state, lines)
    assert state["attempts"][-1]["device"] == "pc" and state["engine"]["platform"] == "linux-x86_64"
    out = state["outputs"]["copy"]
    assert out["sha256"] == sha(b"cells\n") and (folder.job("research-project", "far") / "out" / "copy").read_bytes() == b"cells\n"
    end = time.monotonic() + 10  # it is done once the unit is told; the unit clears its folders just after
    while program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    assert not list((tmp / "pc" / "work").glob("*/*")) and not list((tmp / "pc" / "given").glob("*/*"))  # the unit keeps nothing


def test_a_job_that_names_no_platform_stays_on_this_machine(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    desk.submit("owner", job("near", ["/usr/bin/true"]))
    state = drive(runner, folder, "owner", "near")
    assert state["state"] == "done" and state["attempts"][-1]["device"] == "mini"


def test_cancel_reaches_the_unit_and_stops_its_command(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    mark = f"sleep 61.{secrets.randbelow(10**6)}"  # this run's own: another run of these tests may be on the machine too
    desk.submit("owner", job("slowfar", ["/bin/sh", "-c", f"{mark} & {mark}"], requires={"platform": "linux-x86_64"}))
    drive(runner, folder, "owner", "slowfar", until=("running",))
    end = time.monotonic() + 10
    while not program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    time.sleep(0.5)
    desk.cancel("owner", "slowfar")
    state = drive(runner, folder, "owner", "slowfar")
    assert state["state"] == "cancelled", state
    assert not subprocess.run(["pgrep", "-f", mark], capture_output=True, text=True).stdout.strip()


def test_a_unit_says_to_its_host_how_many_jobs_run_on_it_and_none_once_they_have_ended(pool):
    """What the page's "update this machine" goes by on a machine that runs jobs for another one's job service: read the
    way its host reads it, from the lines the unit itself says."""
    from fjotur.host.supervise import Supervisor

    folder, desk, runner, program, units, tmp, lines = pool
    told = lambda: [json.loads(line[len("JOBS NOW "):]) for line in lines if line.startswith("JOBS NOW ") and "queued" not in line]  # noqa: E731 - not the job service's own
    assert told() == [{"running": 0}]
    seconds = [f"30.{secrets.randbelow(10**6)}" for _ in range(2)]  # this run's own: another run of these tests may be on the machine too
    for n, s in enumerate(seconds):
        desk.submit("owner", job(f"told{n}", ["/bin/sleep", s], requires={"platform": "linux-x86_64"}))
    end = time.monotonic() + 60
    while len(program.attempts) < 2 and time.monotonic() < end:
        runner.step()
        time.sleep(0.05)
    assert told()[-1] == {"running": 2}, lines
    host = Supervisor({"pc.programs": ["unit"]}, lambda c: type("P", (), {"stdout": [], "pid": 1, "poll": lambda self: None})(), lambda s: None)
    host.step()
    host._pass_on(host.workers["pc.programs"], type("P", (), {"stdout": [line + "\n" for line in lines if '"queued"' not in line]})())
    assert host.snapshot()["pc.programs"]["jobs_now"] == {"running": 2}
    for n in range(2):
        desk.cancel("owner", f"told{n}")
        drive(runner, folder, "owner", f"told{n}")
    end = time.monotonic() + 10
    while program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    time.sleep(0.2)  # it is said just after
    assert told()[-1] == {"running": 0}, lines


def test_a_unit_being_updated_takes_no_new_job_lets_the_one_it_has_go_on_and_takes_them_again_after(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    [unit] = units.connected()
    marks = [f"30.{secrets.randbelow(10**6)}" for _ in range(2)]  # this run's own: another run of these tests may be on the machine too
    desk.submit("owner", job("before", ["/bin/sleep", marks[0]], requires={"platform": "linux-x86_64"}))
    drive(runner, folder, "owner", "before", until=("running",))
    end = time.monotonic() + 30
    while not program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    program.memory.take(json.dumps({"no_new_jobs": "this machine is being updated"}))
    desk.submit("owner", job("after", ["/bin/sleep", marks[1]], requires={"platform": "linux-x86_64"}))
    said = "pc.programs takes no new job for now: this machine is being updated"
    end = time.monotonic() + 30  # at first it may be sent there, and comes back uncounted; then the job service knows
    while not ((state := folder.state("owner", "after")) and state["state"] == "queued" and said in state["waiting"]) and time.monotonic() < end:
        runner.step()
        time.sleep(0.05)
    assert said in state["waiting"], (state, lines)
    assert {a["end"] for a in state["attempts"]} <= {"yielded"} and len(program.attempts) == 1
    assert folder.state("owner", "before")["state"] == "running" and unit.not_now
    program.memory.take(json.dumps({"no_new_jobs": None}))  # it failed, say
    drive(runner, folder, "owner", "after", until=("running",))
    for key in ("before", "after"):
        desk.cancel("owner", key)
        drive(runner, folder, "owner", key)


def test_where_the_job_service_s_own_machine_is_updated_no_job_starts_anywhere(pool):
    """It ends with the update, and with it every job it has given out."""
    from fjotur.job.host_memory import HostMemory

    folder, desk, runner, program, units, tmp, lines = pool
    runner.memory = HostMemory()
    runner.memory.take(json.dumps({"no_new_jobs": "this machine is being updated"}))
    desk.submit("owner", job("here", ["/usr/bin/true"]))
    desk.submit("owner", job("far", ["/usr/bin/true"], requires={"platform": "linux-x86_64"}))
    for _ in range(5):
        runner.step()
        time.sleep(0.05)
    for key in ("here", "far"):
        state = folder.state("owner", key)
        assert state["state"] == "queued" and "this machine is being updated" in state["waiting"], state
    runner.memory.take(json.dumps({"no_new_jobs": None}))
    assert drive(runner, folder, "owner", "here")["state"] == drive(runner, folder, "owner", "far")["state"] == "done"


def test_a_unit_that_yields_puts_the_job_back_without_counting_it(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    seconds = f"30.{secrets.randbelow(10**6)}"  # this run's own: another run of these tests may be on the machine too
    desk.submit("owner", job("yield", ["/bin/sleep", seconds], requires={"platform": "linux-x86_64"}))
    drive(runner, folder, "owner", "yield", until=("running",), seconds=60)
    end = time.monotonic() + 30  # generous: on a busy machine the unit is slow to start its attempt
    while not program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    assert program.attempts, "the unit never started the attempt"
    program.ending.set()  # the host closed its input: the owner came back
    state = drive(runner, folder, "owner", "yield", until=("queued",), seconds=60)
    assert state["attempts"][-1]["end"] == "yielded"  # not counted: it waits for the machine (or another) to come back
    assert state["state"] == "queued"


def test_a_unit_that_is_lost_puts_the_job_back_as_lost(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    seconds = f"31.{secrets.randbelow(10**6)}"  # this run's own: another run of these tests may be on the machine too
    desk.submit("owner", job("lost", ["/bin/sleep", seconds], requires={"platform": "linux-x86_64"}))
    drive(runner, folder, "owner", "lost", until=("running",))
    # Every wait below is a deadline, not a duration: each ends as soon as what it waits for is so, and is long because a
    # machine busy with other work (load 100 on the shared one) can be that slow to start or stop a process.
    end = time.monotonic() + 60
    while not program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    assert program.attempts
    program.ending.set()  # it will not come back
    units.connected()[0].link.abort()  # the connection breaks under it
    state = drive(runner, folder, "owner", "lost", until=("queued",), seconds=60)
    assert state["attempts"][-1]["end"] == "device lost"
    end = time.monotonic() + 60  # put back, it says it is to start again; the runner's next look says what it waits for
    while not state["waiting"].startswith("waiting for") and time.monotonic() < end:
        time.sleep(0.05)
        runner.step()
        state = folder.state("owner", "lost")
    assert state["waiting"] == ("waiting for a linux-x86_64 machine to connect; its last attempt was stopped part way "
                                "(the machine it was on was lost) and it is tried again by itself")  # it waits for one to come back
    end = time.monotonic() + 60  # the unit sees its connection gone and stops its attempt
    while program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    assert not program.attempts

    def still_running() -> str:
        return subprocess.run(["pgrep", "-f", f"/bin/sleep {seconds}"], capture_output=True, text=True).stdout.strip()

    end = time.monotonic() + 30  # the process it stopped may take a moment to be gone
    while still_running() and time.monotonic() < end:
        time.sleep(0.1)
    assert not still_running()


def test_a_job_waits_for_a_machine_of_its_platform(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    desk.submit("owner", job("win", ["/usr/bin/true"], requires={"platform": "windows-x86_64"}))
    runner.step()
    assert folder.state("owner", "win")["waiting"] == "waiting for a windows-x86_64 machine to connect"


def test_the_job_service_needs_none_of_the_engines():
    code = ("import sys, fjotur.job.__main__, fjotur.job.unit, fjotur.job.units, fjotur.job.run;"
            "print(sorted(m for m in ('numpy', 'mlx', 'torch', 'transformers') if m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_files_and_folders_cross_in_parts_both_ways(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    big = bytes(range(256)) * 40  # 10 kB: ten parts and a bit
    (tmp / "big.bin").write_bytes(big)
    (tmp / "tree" / "sub").mkdir(parents=True)
    (tmp / "tree" / "sub" / "leaf.txt").write_bytes(b"leaf\n")
    import tarfile

    with tarfile.open(tmp / "tree.tar", "w") as tar:
        tar.add(tmp / "tree" / "sub", arcname="sub")
    tree = (tmp / "tree.tar").read_bytes()

    desk.submit("owner", job("parts", ["/bin/sh", "-c", "cat in/big in/big > out/twice && cp -R in/tree/. out/copied/"],
                             requires={"platform": "linux-x86_64"},
                             inputs={"big": {"path": str(tmp / "big.bin"), "sha256": sha(big)},
                                     "tree": {"path": str(tmp / "tree.tar"), "sha256": sha(tree), "unpack": True}},
                             outputs={"twice": {"max_bytes": 10**6, "return": True},
                                      "copied": {"max_bytes": 10**6, "return": True, "directory": True}}))
    state = drive(runner, folder, "owner", "parts")
    assert state["state"] == "done", (state.get("reason"), state.get("detail"), lines[-3:])
    out = folder.job("owner", "parts") / "out"
    assert (out / "twice").read_bytes() == big + big and (out / "copied" / "sub" / "leaf.txt").read_bytes() == b"leaf\n"
    assert "size" not in state["outputs"]["twice"]  # what crossed is not part of the record
    assert not (folder.job("owner", "parts") / "sending").exists() and not (folder.job("owner", "parts") / "received").exists()
    end = time.monotonic() + 10  # it is done once the unit is told; the unit clears its folders just after
    while program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    assert not list((tmp / "pc" / "given").glob("*/*"))  # the unit keeps nothing handed to it


def test_a_unit_without_the_disk_for_the_inputs_says_so(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    program.free_disk = lambda path: 2**30
    (tmp / "data").write_bytes(b"x")
    desk.submit("owner", job("full", ["/usr/bin/true"], requires={"platform": "linux-x86_64"},
                             inputs={"data": {"path": str(tmp / "data"), "sha256": sha(b"x")}}))
    state = drive(runner, folder, "owner", "full")
    assert state["state"] == "failed" and state["reason"] == "cannot_meet" and "GiB is free" in state["detail"], state


def _while_crossing(tmp, desk, runner, folder, program, key):
    big = b"z" * 3_000_000  # three thousand parts: long enough to step in while it crosses
    (tmp / "slow.bin").write_bytes(big)
    desk.submit("owner", job(key, ["/usr/bin/true"], requires={"platform": "linux-x86_64"},
                             inputs={"slow": {"path": str(tmp / "slow.bin"), "sha256": sha(big)}}))
    drive(runner, folder, "owner", key, until=("running",))
    end = time.monotonic() + 10
    while not list((tmp / "pc" / "given").glob("*/slow.received")) and time.monotonic() < end:
        time.sleep(0.01)
    assert list((tmp / "pc" / "given").glob("*/slow.received")), "the input did not start crossing"


def test_cancel_while_an_input_crosses_stops_it_and_keeps_nothing(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    _while_crossing(tmp, desk, runner, folder, program, "cancelcross")
    desk.cancel("owner", "cancelcross")
    state = drive(runner, folder, "owner", "cancelcross")
    assert state["state"] == "cancelled", state
    end = time.monotonic() + 10
    while program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    assert not program.attempts and not list((tmp / "pc" / "given").glob("*/*"))


def test_a_unit_lost_while_an_input_crosses_puts_the_job_back_as_lost(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    _while_crossing(tmp, desk, runner, folder, program, "lostcross")
    # The connection goes, and the unit is told to end only once it has seen that, its attempt over: told to end
    # while it still has the attempt it gives it up itself and says "yielded", and then this is a test of a unit that
    # ended, not of one that was lost.
    units.connected()[0].link.abort()
    end = time.monotonic() + 10
    while program.attempts and time.monotonic() < end:
        time.sleep(0.01)
    assert not program.attempts, "the unit did not see its connection go"
    program.ending.set()  # it takes the job no more: sent again to a unit that is there, it would be run and done
    state = drive(runner, folder, "owner", "lostcross", until=("queued",))
    # The attempt that was on the unit when its connection went is the first. There may be a second: a unit keeps a
    # spare connection at the meeting point, the job service finds it there again before the unit has closed it, and
    # a job sent to a unit that is ending is answered as yielded (or that connection goes too, under it). So the last
    # attempt is not the one to ask of; of a later one, only that the job was not run.
    assert state["attempts"][0]["end"] == "device lost", state
    assert all(a["end"] in ("yielded", "device lost") for a in state["attempts"][1:]), state


def test_a_unit_speaking_another_protocol_is_not_taken_and_the_log_says_so(pool, monkeypatch):
    folder, desk, runner, program, units, tmp, lines = pool
    import fjotur.job.unit as unit_module

    monkeypatch.setattr(unit_module, "PROTOCOL", 1)
    old = ProgramUnit("mbp.programs", "mbp", 4, 8, tmp / "mbp", Here("mbp", "macos-arm64"), say=lines.append)
    serving = threading.Thread(target=old.serve, args=(units.meeting.address, SECRET), daemon=True)
    serving.start()
    end = time.monotonic() + 10
    while not any("speaks protocol 1" in line for line in lines) and time.monotonic() < end:
        units.connected()
        time.sleep(0.05)
    assert any("mbp.programs" in line and "speaks protocol 1" in line for line in lines), lines
    assert [u.name for u in units.connected()] == ["pc.programs"]
    old.ending.set()
    serving.join(10)


def test_a_program_unit_is_known_as_one_and_answers_a_models_request_with_a_refusal(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    from fjotur.link import TransportError

    assert units.meeting.kind_of("pc.programs") == "program"
    started = time.monotonic()
    with pytest.raises(TransportError, match="program unit"):  # not left waiting for an answer that never comes
        units.meeting.agent("pc.programs", timeout=20).size_of([])
    assert time.monotonic() - started < 5


def test_the_meeting_point_in_the_same_program_also_says_which_is_a_program_unit(tmp_path):
    from fjotur.transport import MeetingPoint

    point = MeetingPoint(SECRET)
    program = ProgramUnit("pc.programs", "pc", 8, 16, tmp_path / "pc", Here("pc", "linux-x86_64"), say=lambda line: None)
    serving = threading.Thread(target=program.serve, args=(point.address, SECRET), daemon=True)
    serving.start()
    try:
        assert point.came("pc.programs", 10)
        assert point.kind_of("pc.programs") == "program" and point.kind_of("pc.card") == "model"
    finally:
        program.ending.set()
        serving.join(10)
        point.close()


def test_a_unit_that_could_not_connect_says_when_it_is_connected_again(tmp_path):
    import socket

    from fjotur.transport import MeetingPoint

    with socket.socket() as spare:  # a port with nothing behind it yet
        spare.bind(("127.0.0.1", 0))
        port = spare.getsockname()[1]
    lines = []
    program = ProgramUnit("pc.programs", "pc", 8, 16, tmp_path / "pc", Here("pc", "linux-x86_64"), say=lines.append)
    serving = threading.Thread(target=program.serve, args=(("127.0.0.1", port), SECRET), daemon=True)
    serving.start()
    point = None
    try:
        end = time.monotonic() + 10
        while not any(line.startswith("NOT CONNECTED") for line in lines) and time.monotonic() < end:
            time.sleep(0.05)
        point = MeetingPoint(SECRET, port=port)
        end = time.monotonic() + 15
        while not (point.here("pc.programs", 0.5) and lines[-1].startswith("CONNECTED")) and time.monotonic() < end:
            time.sleep(0.1)
        assert lines[-1].startswith(f"CONNECTED to 127.0.0.1:{port} again"), lines  # not left with the failure as its last word
    finally:
        program.ending.set()
        serving.join(10)
        if point is not None:
            point.close()


def test_a_unit_runs_as_many_at_once_as_its_threads_have_room_for_and_a_pause_puts_them_all_back(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    marks = [f"40.{secrets.randbelow(10**6)}" for _ in range(5)]  # this run's own: another run may be on the machine too
    for n, seconds in enumerate(marks):
        desk.submit("owner", job(f"many{n}", ["/bin/sleep", seconds], requires={"platform": "linux-x86_64"}))
    end = time.monotonic() + 60  # a deadline: on a busy machine the unit is slow to start its attempts
    while len(program.attempts) < 4 and time.monotonic() < end:
        runner.step()
        time.sleep(0.05)
    assert len(program.attempts) == 4, lines  # 8 threads lent, 2 a job
    for _ in range(5):
        runner.step()
        time.sleep(0.05)
    states = {n: folder.state("owner", f"many{n}") for n in range(5)}
    waiting = [s for s in states.values() if s["state"] == "queued"]
    assert len(waiting) == 1 and waiting[0]["waiting"] == "waiting for 2 threads on pc.programs (0 of 8 are not given out)"
    program.ending.set()  # the owner came back: every attempt on it stops, none counted
    end = time.monotonic() + 60
    while any((folder.state("owner", f"many{n}") or {}).get("state") == "running" for n in range(5)) and time.monotonic() < end:
        runner.step()
        time.sleep(0.05)
    states = {n: folder.state("owner", f"many{n}") for n in range(5)}
    assert all(s["state"] == "queued" for s in states.values()), states
    ended = [s["attempts"][-1]["end"] for s in states.values() if s["attempts"]]
    assert ended.count("yielded") >= 4 and set(ended) == {"yielded"}, (ended, lines[-25:])
    end = time.monotonic() + 30
    while any(subprocess.run(["pgrep", "-f", f"/bin/sleep {m}"], capture_output=True, text=True).stdout.strip() for m in marks) \
            and time.monotonic() < end:
        time.sleep(0.1)
    assert not any(subprocess.run(["pgrep", "-f", f"/bin/sleep {m}"], capture_output=True, text=True).stdout.strip() for m in marks)


def test_a_unit_that_does_not_say_how_many_takes_one_and_memory_counts_what_its_jobs_may_still_grow_to():
    from fjotur.job.units import Unit

    old = Unit("pc.programs", "pc", "linux-x86_64", "cpu", 8, 16.0, 16.0, link=None, heard=0.0)
    assert old.seats == 1 and old.room(2, 1) is None
    old.take("a1", 2, 1)
    assert old.room(2, 1) == "pc.programs takes 1 at once and has 1"
    old.let_go("a1")
    assert old.room(2, 1) is None

    unit = Unit("pc.programs", "pc", "linux-x86_64", "cpu", 8, 16.0, 10.0, link=None, heard=0.0, seats=8)
    unit.take("a1", 2, 6)
    unit.running["a1"]["holding"] = 1.0  # it holds 1 of its 6 so far: the 10 free now may lose 5 more to it
    assert unit.room(2, 6) == "waiting for 6 GiB of memory to be free on pc (5.0 GiB is)"
    assert unit.room(2, 5) is None
    unit.take("a2", 2, 5)
    assert unit.room(2, 6) == "waiting for 6 GiB on pc.programs (5 of 16 GiB are not given out)"


def test_a_job_too_big_for_this_machine_goes_to_one_that_lends_as_much(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    runner.lend = Lend(2, 4, ("owner",))
    either = {"requires": {"platform": ["macos-arm64", "linux-x86_64"]}}
    for key, threads, memory in (("threads", 3, 1), ("memory", 1, 6)):
        desk.submit("owner", job(key, ["/usr/bin/true"], **either, resources={"threads": threads, "memory_gib": memory, "max_minutes": 1}))
        state = drive(runner, folder, "owner", key)
        assert state["state"] == "done" and state["attempts"][-1]["device"] == "pc", (state, lines)
    desk.submit("owner", job("no-one", ["/usr/bin/true"], **either, resources={"threads": 9, "memory_gib": 1, "max_minutes": 1}))
    state = drive(runner, folder, "owner", "no-one")  # and what no machine lends still ends at once, saying so
    assert state["state"] == "failed" and state["detail"] == "9 threads asked, 2 lent here"


def test_it_waits_for_that_machine_when_it_is_busy_or_has_gone(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    runner.lend = Lend(2, 4, ("owner",))
    [unit] = units.connected()
    unit.take("other", 8, 1)
    desk.submit("owner", job("big", ["/usr/bin/true"], requires={"platform": ["macos-arm64", "linux-x86_64"]},
                             resources={"threads": 3, "memory_gib": 1, "max_minutes": 1}))
    runner.step()
    assert folder.state("owner", "big")["state"] == "queued"
    units.connected = lambda: []
    runner.step()
    state = folder.state("owner", "big")
    assert state["state"] == "queued" and state["waiting"] == "waiting for a machine that lends as much to connect again (3 threads asked, 2 lent here)"
    del units.connected
    unit.let_go("other")
    assert drive(runner, folder, "owner", "big")["attempts"][-1]["device"] == "pc"


def test_a_job_naming_several_platforms_runs_here_and_on_units_wherever_there_is_room(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    marks = [f"41.{secrets.randbelow(10**6)}" for _ in range(4)]
    for n, seconds in enumerate(marks):
        desk.submit("owner", job(f"spread{n}", ["/bin/sleep", seconds], requires={"platform": ["macos-arm64", "linux-x86_64"]},
                                 resources={"threads": 4, "memory_gib": 1, "max_minutes": 1}))
    end = time.monotonic() + 60
    while (len(runner.here) < 2 or len(program.attempts) < 2) and time.monotonic() < end:
        runner.step()
        time.sleep(0.05)
    devices = sorted(folder.state("owner", f"spread{n}")["attempts"][-1]["device"] for n in range(4))
    assert devices == ["mini", "mini", "pc", "pc"], (devices, lines)
    for n in range(4):
        desk.cancel("owner", f"spread{n}")
    for n in range(4):
        assert drive(runner, folder, "owner", f"spread{n}")["state"] == "cancelled"


def test_a_cancel_that_comes_as_an_attempt_ends_is_not_lost(pool):
    """The attempt has put its job back in the line and is not let go of yet: it no longer looks whether it is cancelled."""
    folder, desk, runner, program, units, tmp, lines = pool
    desk.submit("owner", job("between", ["/bin/sleep", f"30.{secrets.randbelow(10**6)}"], requires={"platform": "linux-x86_64"}))
    drive(runner, folder, "owner", "between", until=("running",))
    attempt = next(iter(runner.remote.values()))
    let_go, go = attempt.unit.let_go, threading.Event()
    attempt.unit.let_go = lambda name: (go.wait(30), let_go(name))
    attempt.memory_stop = 1  # stopped, and not counted: back in the line
    drive(runner, folder, "owner", "between", until=("queued",))
    desk.cancel("owner", "between")
    runner.step()
    assert attempt.cancel.is_set() and folder.state("owner", "between")["state"] == "queued"
    go.set()
    assert drive(runner, folder, "owner", "between", seconds=10)["state"] == "cancelled"


def test_a_unit_stops_its_newest_job_when_its_host_asks_for_memory_back_and_the_job_goes_back_uncounted(pool):
    folder, desk, runner, program, units, tmp, lines = pool
    seconds = f"30.{secrets.randbelow(10**6)}"
    desk.submit("owner", job("roomy", ["/bin/sleep", seconds], requires={"platform": "linux-x86_64"}))
    drive(runner, folder, "owner", "roomy", until=("running",), seconds=60)
    end = time.monotonic() + 30
    while not program.attempts and time.monotonic() < end:
        time.sleep(0.05)
    assert program.attempts, "the unit never started the attempt"
    attempt = next(iter(program.attempts))
    program.memory.take(json.dumps({"seq": 1, "room_gib": 0, "cap_gib": 2, "take_new": False, "why": "short",
                                    "stop": {"id": 5, "all": False}}))
    state = drive(runner, folder, "owner", "roomy", until=("queued",), seconds=60)
    assert state["attempts"][-1]["end"] == "memory"  # back in the line, not counted against it
    end = time.monotonic() + 10
    while f"MEMORY STOPPED 5 {attempt}" not in lines and time.monotonic() < end:
        time.sleep(0.05)
    assert f"MEMORY STOPPED 5 {attempt}" in lines
    assert program._free() == 0.0  # it takes none while its host says so
    program.memory.take(json.dumps({"seq": 2, "room_gib": 1.5, "cap_gib": None, "take_new": True}))
    assert program._free() == min(1.5, program.tools.free_memory_gib())
    desk.cancel("owner", "roomy")
    drive(runner, folder, "owner", "roomy")


def test_only_the_pools_job_service_reaches_a_unit_that_runs_command_jobs(tmp_path):
    """Units of a model hand work to one another by way of the meeting point; no machine has anything to hand a unit
    that runs command jobs, whatever its role: jobs come to it from the pool's job service."""
    from fjotur import members
    from fjotur.transport import MeetingPoint

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=members.Members(folder), coordinators={"c:jobs": b"of the job service"})
    at = f"127.0.0.1:{point.address[1]}"
    lender, _ = members.take_invite(members.invite(folder, "lender", at))
    unit = ProgramUnit("lender.commands", "lender", 2, 2, tmp_path / "lender", Here("lender"), say=lambda line: None)
    serving = threading.Thread(target=unit.serve, args=(point.address, lender.secret.encode(), lender.identity()), daemon=True)
    early, _ = members.take_invite(members.invite(folder, "early", at))
    told = []
    asking = threading.Thread(target=lambda: told.append(members.ask(point.address, early.identity(), early.secret, {"to": "lender.commands"})))
    asking.start()  # asked for before it is here, and before what it is can be known
    time.sleep(0.5)
    serving.start()
    try:
        assert point.came("lender.commands", 30)
        asking.join(30)
        assert told and "ok" not in told[0]
        for role in ("owner", "supplier"):
            other, _ = members.take_invite(members.invite(folder, f"other-{role}", at, role=role))
            said = members.ask(point.address, other.identity(), other.secret, {"to": "lender.commands"})
            assert "ok" not in said and "message" in said, role
        said = members.ask(point.address, lender.identity(), lender.secret, {"to": "lender.commands"})  # not even its own machine
        assert "ok" not in said
        assert members.ask(point.address, "c:jobs", "of the job service", {"to": "lender.commands"}) == {"ok": True}
    finally:
        unit.ending.set()
        serving.join(30)
        point.close()
