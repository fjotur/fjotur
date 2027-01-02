"""What a container or a service may have of a Linux machine, read from the kernel's files (a tree of them made here)."""

import dataclasses
import json

import pytest

from fjotur.host import inventory as inv
from fjotur.host.limits import CgroupLimits, MemoryLimit, processors_here, whole_processors
from fjotur.host.memory import BACK_S, GIB, LOW_FOR_S, OUT_S, Lending
from fjotur.host.memory_now import LinuxMemory, Reading

MIB = 2**20


def machine(tmp_path, cgroup, mounts, files, meminfo=(64 * GIB, 50 * GIB)):
    """A Linux machine's files: ``cgroup`` and ``mounts`` as ``/proc/self`` says them, ``files`` under its root."""
    (tmp_path / "proc" / "self").mkdir(parents=True)
    (tmp_path / "proc" / "self" / "cgroup").write_text(cgroup)
    (tmp_path / "proc" / "self" / "mountinfo").write_text(mounts)
    (tmp_path / "proc" / "meminfo").write_text(f"MemTotal: {meminfo[0] // 1024} kB\nMemAvailable: {meminfo[1] // 1024} kB\n")
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(text))
    return CgroupLimits(tmp_path / "proc", tmp_path)


V2 = "30 23 0:26 / /sys/fs/cgroup rw,nosuid shared:4 - cgroup2 cgroup2 rw,nsdelegate\n"
SERVICE = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/fjotur-host.service\n"
AT = "sys/fs/cgroup/user.slice/user-1000.slice"


def test_a_container_s_memory_limit_counts_what_the_kernel_would_give_back_as_left(tmp_path):
    # 5 GiB used, of it 3 of files read (the model's mapped weights) and 0.5 of shared memory, which "file" holds too
    # and which nothing gives back: 2 are really taken.
    stat = f"anon {GIB}\nfile {int(3.5 * GIB)}\nshmem {GIB // 2}\nactive_file {GIB}\ninactive_file {2 * GIB}\nslab_reclaimable 0\n"
    limits = machine(tmp_path, "0::/\n", V2, {"sys/fs/cgroup/memory.max": 6 * GIB, "sys/fs/cgroup/memory.current": 5 * GIB,
                                              "sys/fs/cgroup/memory.stat": stat, "sys/fs/cgroup/memory.high": "max"})
    found = limits.memory()
    assert (found.limit_bytes, found.left_bytes) == (6 * GIB, 4 * GIB)
    r = LinuxMemory(tmp_path / "proc", limits).now()
    assert (r.total_bytes, r.available_bytes, r.limit_bytes, r.limit_left_bytes) == (64 * GIB, 50 * GIB, 6 * GIB, 4 * GIB)
    assert r.room(12.8 * GIB, GIB) == 3 * GIB  # what the owner keeps is of the machine, not taken from the limit too


def test_what_a_limit_leaves_not_read_is_said_to_be_so(tmp_path):
    group = "sys/fs/cgroup"
    limits = machine(tmp_path, "0::/\n", V2, {f"{group}/memory.max": 6 * GIB, f"{group}/memory.current": 5 * GIB})
    memory = LinuxMemory(tmp_path / "proc", limits)
    assert memory.now().room_known is True
    (tmp_path / group / "memory.current").unlink()
    r = memory.now()
    assert r.limit_left_bytes is None and r.room_known is False
    (tmp_path / group / "memory.max").write_text("max")
    assert memory.now().room_known is True  # no limit, and that is known
    assert LinuxMemory(tmp_path / "proc", CgroupLimits(tmp_path / "none", tmp_path)).now().room_known is False


def test_the_nearest_limit_of_every_group_above_holds(tmp_path):
    files = {f"{AT}/memory.max": 8 * GIB, f"{AT}/memory.current": 7 * GIB,  # the user's slice: 1 left, others' use in it
             f"{AT}/user@1000.service/memory.max": "max", f"{AT}/user@1000.service/memory.current": 3 * GIB,
             f"{AT}/user@1000.service/app.slice/fjotur-host.service/memory.high": 4 * GIB,
             f"{AT}/user@1000.service/app.slice/fjotur-host.service/memory.current": 2 * GIB}
    found = machine(tmp_path, SERVICE, V2, files).memory()
    assert (found.limit_bytes, found.left_bytes) == (4 * GIB, 1 * GIB)


@pytest.mark.parametrize("files", [{}, {"sys/fs/cgroup/memory.max": "max", "sys/fs/cgroup/memory.current": GIB, "sys/fs/cgroup/cpu.max": "max 100000"}])
def test_no_limit_is_no_limit(tmp_path, files):
    limits = machine(tmp_path, "0::/\n", V2, files)
    assert limits.memory() is None and limits.processors() is None
    assert LinuxMemory(tmp_path / "proc", limits).now() == Reading(64 * GIB, 50 * GIB, None)


def test_a_system_that_says_nothing_of_groups_is_not_limited(tmp_path):
    limits = CgroupLimits(tmp_path / "none", tmp_path)
    assert limits.memory() is None and limits.processors() is None


V1 = ("33 32 0:28 /docker/abc /sys/fs/cgroup/memory ro - cgroup cgroup rw,memory\n"
      "34 32 0:29 /docker/abc /sys/fs/cgroup/cpu,cpuacct ro - cgroup cgroup rw,cpu,cpuacct\n")


@pytest.mark.parametrize("own", ["/docker/abc", "/"])  # as a container sees its path: the machine's, or its own namespace's
def test_v1_s_limits_with_swap_and_its_word_for_none(tmp_path, own):
    memory = "sys/fs/cgroup/memory/memory"
    files = {f"{memory}.limit_in_bytes": 4 * GIB, f"{memory}.usage_in_bytes": 3 * GIB, f"{memory}.stat": f"total_active_file {GIB}\ntotal_inactive_file 0\n",
             f"{memory}.memsw.limit_in_bytes": 4 * GIB, f"{memory}.memsw.usage_in_bytes": int(3.5 * GIB),  # half a GiB swapped out
             "sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us": 250000, "sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us": 100000}
    limits = machine(tmp_path, f"9:memory:{own}\n4:cpu,cpuacct:{own}\n0::/\n", V1, files)
    found = limits.memory()
    assert (found.limit_bytes, found.left_bytes) == (4 * GIB, int(1.5 * GIB)) and limits.processors() == 2.5
    for kind in ("", "memsw."):
        (tmp_path / f"{memory}.{kind}limit_in_bytes").write_text("9223372036854771712")
    (tmp_path / "sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us").write_text("-1")
    assert limits.memory() is None and limits.processors() is None  # read afresh at each look


def test_a_limited_group_s_own_waiting_for_memory_is_pressure(tmp_path):
    stalled = "some avg10=30.0 avg60=0 avg300=0 total=1\nfull avg10=12.0 avg60=0 avg300=0 total=1\n"
    limits = machine(tmp_path, "0::/\n", V2, {"sys/fs/cgroup/memory.max": GIB, "sys/fs/cgroup/memory.current": 0, "sys/fs/cgroup/memory.pressure": stalled,
                                              "proc/pressure/memory": stalled.replace("30.0", "0.0").replace("12.0", "0.0")})
    assert LinuxMemory(tmp_path / "proc", limits).now().pressure == "critical"
    (tmp_path / "sys/fs/cgroup/memory.max").write_text("max")
    assert LinuxMemory(tmp_path / "proc", limits).now().pressure == "normal"  # not limited: the machine's word alone, as before


def test_a_share_of_the_processors_time_gives_whole_processors():
    assert [whole_processors(8, share) for share in (None, 1.5, 0.5, 4.0, 20.0)] == [8, 1, 1, 4, 8]
    assert processors_here(None) is None


def test_stock_is_what_the_group_may_have():
    class Limits:
        def __init__(self, memory, cpus):
            self.memory, self.processors = lambda: memory, lambda: cpus

    class OneNode:
        def counts(self):
            return ()

    files = {"/proc/cpuinfo": "", "/proc/meminfo": f"MemTotal: {64 * GIB // 1024} kB\n"}
    for memory, cpus, expected in ((None, None, (8, 64 * GIB)), (MemoryLimit(2 * GIB, GIB), 2.5, (2, 2 * GIB)), (MemoryLimit(100 * GIB, GIB), 16.0, (8, 64 * GIB))):
        found = inv.LinuxProber(lambda words: "", "x86_64", read=files.__getitem__, allowed=lambda: set(range(8)), nodes=OneNode(),
                                limits=Limits(memory, cpus)).processor()
        assert (found.logical_cores, found.memory_bytes) == expected


# -- what is lent already, under a limit ------------------------------------------------------------------------------


class Reader:
    """A 64 GiB machine with 50 free, whose group has a limit: the model unit's own memory and its mapped files in it."""

    def __init__(self, limit_gib=None, others_gib=0.4, model_gib=0.0, available_gib=50.0):
        self.limit, self.others, self.model, self.available, self.jobs = limit_gib, others_gib, model_gib, available_gib, 0.0

    def holds(self, pid):
        return int(self.model * GIB)

    def holds_with_all_it_started(self, pid):
        return int(self.jobs * GIB)

    def now(self):
        r = Reading(64 * GIB, int((self.available - self.model) * GIB), "normal")
        if self.limit is None:
            return r
        return dataclasses.replace(r, limit_bytes=int(self.limit * GIB), limit_left_bytes=max(0, int((self.limit - self.others - self.model - self.jobs) * GIB)))


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def lending(reader, lent_gib, jobs=()):
    clock, told = Clock(), []
    lent = Lending(reader, {"box.cpu": int(lent_gib * GIB)}, jobs, lambda worker, line: told.append(json.loads(line)) or True,
                   lambda name: 4242, clock=clock, say=lambda line: None)
    return lent, clock, told


def run(lent, clock, seconds):
    until = clock.t + seconds
    while clock.t < until:
        clock.t += 2.0
        lent.look()


@pytest.mark.parametrize("model_gib", [0.0, 2.0, 4.0])  # not loaded yet, half its share taken, all of it
def test_a_unit_that_fits_under_the_limit_is_not_taken_back(model_gib):
    # 4 lent of a limit of 6: the 12.8 GiB the owner of 64 keeps are the machine's, not to be found under the limit too.
    lent, clock, _ = lending(Reader(limit_gib=6, model_gib=model_gib), 4)
    run(lent, clock, 1200)
    assert not lent.held() and lent.short is None and lent.status()["limit_gib"] == 6


def test_a_unit_that_does_not_fit_steps_aside_once_that_has_lasted_and_it_is_said_to_be_the_limit():
    lent, clock, _ = lending(Reader(limit_gib=6, others_gib=0.4), 5.8)  # 0.2 over: short, not far
    run(lent, clock, LOW_FOR_S - 2)
    assert not lent.held()
    run(lent, clock, 4)
    assert lent.held() == {"box.cpu"} and lent.short == {"code": "limit", "short_gib": 0.2, "limit_gib": 6.0}


def test_far_over_the_limit_steps_aside_by_the_limit_s_size_not_the_machine_s():
    # 1.3 over a limit of 6: more than a tenth of it, while a machine of 64 calls 6.4 far. The second look is enough.
    lent, clock, _ = lending(Reader(limit_gib=6, others_gib=1.3), 6)
    run(lent, clock, 4)
    assert lent.held() == {"box.cpu"}


def test_what_stepped_aside_comes_back_by_itself_once_there_is_room_under_the_limit():
    reader = Reader(limit_gib=6, others_gib=3)  # a job beside it takes the room its share needs
    lent, clock, _ = lending(reader, 4)
    run(lent, clock, 20)
    assert lent.held()
    reader.others = 1.4  # it ended: 0.6 is free beyond the share, a twentieth of 6 and not the 3.2 of a machine of 64
    run(lent, clock, OUT_S + BACK_S + 10)
    assert not lent.held()


@pytest.mark.parametrize("limit_gib, lent_gib", [(6, 4), (2, 1.2), (40, 30)])
def test_a_loaded_unit_steps_aside_before_the_limit_is_full_and_comes_back_once_what_filled_it_has_gone(limit_gib, lent_gib):
    # All its share is taken, so nothing is promised any more: what fills the limit is something else in the same group.
    reader = Reader(limit_gib=limit_gib, others_gib=0.05 * limit_gib, model_gib=lent_gib)
    lent, clock, _ = lending(reader, lent_gib)
    run(lent, clock, 60)
    assert not lent.held()
    while not lent.held():
        reader.others += limit_gib / 1000  # a thousandth of the limit at each look: 2 s
        assert reader.others + lent_gib < limit_gib, "the limit was reached with the unit still there"
        run(lent, clock, 2)
    assert lent.short["code"] == "limit" and lent.short["short_gib"] >= 0.1
    reader.model = 0.0  # stopped: its memory is given back, and its share set aside again
    run(lent, clock, OUT_S + BACK_S + 10)
    assert lent.held()  # what filled the limit is still there: it does not come back only to go again
    reader.others = 0.05 * limit_gib
    run(lent, clock, OUT_S + BACK_S + 10)
    assert not lent.held()


def test_a_machine_far_short_gives_all_at_once_though_the_limit_is_filling_too():
    lent, clock, _ = lending(Reader(limit_gib=6, others_gib=1.88, model_gib=4, available_gib=8), 4)  # 4 available, 12.8 kept
    run(lent, clock, 4)
    assert lent.held()


def test_a_limit_filling_fast_is_not_waited_on_and_one_step_up_is():
    # 0.2 GiB a second beside a loaded 4 of 6: looked at every 2 s, a fortieth of the limit would be passed in one look.
    reader = Reader(limit_gib=6, others_gib=0.2, model_gib=4)
    lent, clock, _ = lending(reader, 4)
    lent.look()
    while not lent.held():
        reader.others += 0.4
        assert reader.others < 2, "the limit was reached with the unit still there"
        run(lent, clock, 2)
    assert lent.short["code"] == "limit"
    # The same amount taken once, and no more after it, is no filling: nothing steps aside.
    reader = Reader(limit_gib=6, others_gib=0.2, model_gib=4)
    lent, clock, _ = lending(reader, 4)
    run(lent, clock, 10)
    reader.others = 1.2
    run(lent, clock, 600)
    assert not lent.held()


def test_a_unit_taking_what_it_was_promised_is_not_the_limit_filling():
    reader = Reader(limit_gib=6, others_gib=0.4)
    lent, clock, _ = lending(reader, 5)
    for _ in range(12):  # 0.4 GiB a look, all of its own share
        reader.model += 0.4
        run(lent, clock, 2)
        assert not lent.held() and lent.short is None


@pytest.mark.parametrize("a_look", [0.5, 1.0, 1.5, 2.0])  # GiB; looked at every 2 s
def test_a_command_job_may_take_the_room_it_was_told_of_as_fast_as_it_can(a_look):
    reader = Reader(limit_gib=16, others_gib=0.4, model_gib=8)
    lent, clock, told = lending(reader, 8, jobs=("jobs",))
    run(lent, clock, 10)
    assert told[-1]["room_gib"] == 6.8
    while reader.jobs < 6:
        reader.jobs = min(6.0, reader.jobs + a_look)
        run(lent, clock, 2)
    run(lent, clock, 60)
    assert not lent.held() and all("stop" not in word for word in told)
    # Something else as fast, with the same job there, is still given way to.
    while not lent.held() and all("stop" not in word for word in told):
        reader.others += 0.4
        assert reader.others < 2, "the limit was reached with nothing given back"
        run(lent, clock, 2)


def test_what_a_job_service_holds_is_all_that_was_started_from_it(tmp_path):
    for pid, parent, name, kib in ((10, 1, "python", 100), (11, 10, "sh", 20), (12, 11, "a (b) c", 3000), (20, 1, "other", 9999)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) S {parent} 1 1 0")
        (tmp_path / str(pid) / "status").write_text(f"Name: x\nRssAnon: {kib} kB\n")
    (tmp_path / "meminfo").write_text("")
    assert LinuxMemory(tmp_path, CgroupLimits(tmp_path)).holds_with_all_it_started(10) == 3120 * 1024


def test_a_limit_all_but_full_is_not_waited_on():
    lent, clock, _ = lending(Reader(limit_gib=6, others_gib=1.95, model_gib=4), 4)  # 0.05 left: under a hundredth
    run(lent, clock, 4)
    assert lent.held()


def test_the_machine_s_own_margin_holds_too_where_the_limit_has_room():
    reader = Reader(limit_gib=60, available_gib=16)  # 12.8 kept, 4 lent: short of the owner's, with much left of the limit
    lent, clock, _ = lending(reader, 4)
    run(lent, clock, 20)
    assert lent.held() and lent.short["code"] == "below_keep"
    reader.available = 17.6  # 0.8 free beyond both: less than the one GiB such a machine is to have over
    run(lent, clock, OUT_S + BACK_S + 10)
    assert lent.held()


def test_the_room_for_command_jobs_is_no_more_than_the_limit_leaves():
    lent, clock, told = lending(Reader(limit_gib=10, others_gib=1), 4, jobs=("jobs",))
    lent.look()
    assert told[-1]["room_gib"] == 4.5 and told[-1]["most_gib"] == 5.5  # 10 less 1 used, 4 lent and half a GiB


def test_a_limit_never_reached_changes_nothing_that_is_decided():
    """The same readings with no limit and with one far off: what is held, said and told is the same at every look."""
    readings = [50, 30, 17, 16, 15, 9, 5, 5, 20, 40, 50] + [50] * 8
    seen = []
    for limit in (None, 1000):
        reader = Reader(limit_gib=limit)
        lent, clock, told = lending(reader, 4, jobs=("jobs",))
        steps = []
        for available in readings:
            reader.available = available
            for _ in range(60):
                clock.t += 2.0
                lent.look()
                steps.append((lent.held(), lent.short, lent.take_new, lent.room_gib))
        seen.append((steps, [{k: v for k, v in word.items() if k not in ("why", "stop")} for word in told]))
    assert seen[0] == seen[1] and any(held for held, *_ in seen[0][0]) and not seen[0][0][-1][0]


def test_a_job_s_copies_of_itself_ending_one_after_another_is_no_filling():
    """Each of a job's processes says it holds what they all share: the sum falls as they end, and nothing was taken."""
    reader = Reader(limit_gib=16, others_gib=2, model_gib=4)
    reader.jobs = 14.1  # seven that share 2 GiB, by what each says; the limit has it once
    reader.now = lambda: Reading(64 * GIB, 50 * GIB, "normal", limit_bytes=16 * GIB, limit_left_bytes=8 * GIB)
    lent, clock, told = lending(reader, 4, jobs=("jobs",))
    run(lent, clock, 10)
    for said in (10.1, 6.1, 2.1, 0.1):
        reader.jobs = said
        run(lent, clock, 2)
        assert not lent.held() and lent.short is None and all("stop" not in word for word in told)


def test_a_limit_its_owner_lowers_is_no_filling_and_too_low_a_one_still_is_short():
    reader = Reader(limit_gib=32, others_gib=4, model_gib=4)
    lent, clock, _ = lending(reader, 4)
    run(lent, clock, 10)
    for limit in (24, 16, 12):
        reader.limit = limit
        run(lent, clock, 2)
        assert not lent.held() and lent.short is None
    reader.limit = 8.05  # 0.05 left: under a hundredth
    run(lent, clock, 4)
    assert lent.held() and lent.short["code"] == "limit"


def test_something_else_filling_it_as_a_job_s_copies_end_is_still_given_way_to():
    reader = Reader(limit_gib=16, others_gib=0.4, model_gib=8)
    reader.jobs = 0.0
    lent, clock, _ = lending(reader, 8)
    run(lent, clock, 10)
    while not lent.held():
        reader.others += 1.2
        assert reader.others < 8, "the limit was reached with the unit still there"
        run(lent, clock, 2)


def test_a_process_whose_name_is_cut_inside_a_character_is_counted_with_what_it_started(tmp_path):
    cut = "ab訓練模型測試".encode()[:15]  # Linux keeps 15 bytes of a name, wherever in a character that falls
    for pid, parent, name, kib in ((10, 1, b"python", 100), (11, 10, cut, 3000), (12, 11, b"sh", 20)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_bytes(b"%d (%s) S %d 1 1 0" % (pid, name, parent))
        (tmp_path / str(pid) / "status").write_bytes(b"Name:\t%s\nRssAnon: %d kB\n" % (name, kib))
    assert LinuxMemory(tmp_path, CgroupLimits(tmp_path)).holds_with_all_it_started(10) == 3120 * 1024


def test_a_limit_that_could_not_be_looked_for_once_is_looked_for_again(tmp_path):
    limits = CgroupLimits(tmp_path / "proc", tmp_path)
    assert limits.memory() is None  # nothing can be read yet
    group = tmp_path / "sys/fs/cgroup"
    group.mkdir(parents=True)
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text("0::/\n")
    (tmp_path / "proc/self/mountinfo").write_text("30 23 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n")
    (group / "memory.max").write_text(f"{6 * GIB}\n")
    (group / "memory.current").write_text(f"{GIB}\n")
    assert limits.memory().limit_bytes == 6 * GIB
