import dataclasses
import json

import pytest

from fjotur.host.memory import BACK_S, GIB, LOW_FOR_S, WAITED_FOR_S, OUT_MOST_S, OUT_S, SETTLE_S, STAYED_S, TAKE_AGAIN_S, Lending
from fjotur.host.memory_now import Reading, LinuxMemory
from fjotur.job.host_memory import HostMemory, victim


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Reader:
    def __init__(self, total_gib=64, available_gib=50, pressure="normal", commit_left=None, holds_gib=0.0):
        self.total, self.available, self.pressure, self.commit_left = total_gib, available_gib, pressure, commit_left
        self.holds_gib = holds_gib

    def holds(self, pid):
        return int(self.holds_gib * GIB)

    def now(self):
        return Reading(int(self.total * GIB), int(self.available * GIB), self.pressure,
                       None if self.commit_left is None else int(self.commit_left * GIB))


def lending(reader, models=None, jobs=("jobs",), stopped=(), **kw):
    clock, told, said = Clock(), [], []
    lent = Lending(reader, {"pc.cpu": 16 * GIB} if models is None else models, jobs,
                   lambda worker, line: told.append((worker, json.loads(line))) or True,
                   lambda name: None if name in stopped else 4242, clock=clock, say=said.append, **kw)
    return lent, clock, told, said


def run(lent, clock, seconds, every=2.0):
    end = clock.t + seconds
    while clock.t < end:
        clock.t += every
        lent.look()


def test_the_room_for_command_jobs_leaves_the_owner_and_the_models_theirs_and_a_margin():
    # 64 GiB: the owner keeps 12.8 (a fifth), the model 16 is set aside, and 3.2 (a twentieth) more is left free.
    lent, clock, told, _ = lending(Reader(available_gib=50))
    lent.look()
    word = told[-1][1]
    assert told[-1][0] == "jobs" and word["take_new"] is True and word["cap_gib"] is None
    assert abs(word["room_gib"] - (50 - 16 - 12.8 - 3.2)) < 0.01
    assert abs(word["most_gib"] - (64 - 16 - 12.8 - 3.2)) < 0.01  # with nothing else running: a job asking more never starts
    lent.change(keep_free_gib=20.0, lend_at_most_gib=30.0)
    lent.look()
    assert abs(told[-1][1]["room_gib"] - (50 - 16 - 20 - 3.2)) < 0.01 and abs(told[-1][1]["cap_gib"] - 14) < 0.01
    assert abs(told[-1][1]["most_gib"] - 14) < 0.01  # no more than the owner lends


def test_a_moment_short_stops_new_jobs_and_nothing_running_and_they_are_taken_again_once_there_is_room():
    reader = Reader(available_gib=50)
    lent, clock, told, _ = lending(reader)
    lent.look()
    reader.available = 25  # 25 − 16 − 12.8 < 0
    lent.look()
    assert told[-1][1]["take_new"] is False and "short" in told[-1][1]["why"] and "stop" not in told[-1][1]
    reader.available = 50
    run(lent, clock, 20)
    assert told[-1][1]["take_new"] is False  # not at once: room has to last
    run(lent, clock, 20)
    assert told[-1][1]["take_new"] is True and lent.held() == frozenset()


def test_short_for_a_while_while_the_model_answers_stops_the_newest_job_and_waits_for_it_before_looking_again():
    reader = Reader(available_gib=25)
    lent, clock, told, said = lending(reader)
    lent.heard("pc.cpu", "WORKING 1")
    run(lent, clock, LOW_FOR_S + 2)
    stop = told[-1][1]["stop"]
    assert stop["all"] is False and lent.held() == frozenset()
    run(lent, clock, 10)
    assert told[-1][1]["stop"]["id"] == stop["id"]  # asked again, the same stop, until it is answered
    lent.heard("jobs", f"MEMORY STOPPED {stop['id']} a1")
    lent.look()
    assert "stop" not in told[-1][1] and said[-1].startswith("MEMORY: stopped command job a1")
    run(lent, clock, 18)
    assert "stop" not in told[-1][1]  # settling: memory is looked at again before the next
    run(lent, clock, 12)
    assert told[-1][1]["stop"]["id"] == stop["id"] + 1
    lent.heard("jobs", f"MEMORY STOPPED {stop['id'] + 1} none")  # no job left here: the model is next
    run(lent, clock, 2 + 20 + LOW_FOR_S + 2)
    assert lent.held() == frozenset({"pc.cpu"}) and "stepped aside" in said[-1]


def test_an_idle_model_is_moved_first_by_default_and_always_with_move_model_and_never_first_with_stop_commands():
    for short, busy, first in (("by_busy", False, "model"), ("by_busy", True, "jobs"), ("move_model", True, "model"),
                               ("stop_commands", False, "jobs")):
        lent, clock, told, _ = lending(Reader(available_gib=25), short_of_memory=short)
        if busy:
            lent.heard("pc.cpu", "WORKING 1")
        run(lent, clock, LOW_FOR_S + 2)
        went = "model" if lent.held() else "jobs" if "stop" in told[-1][1] else None
        assert went == first, (short, busy)


def test_a_model_that_worked_a_moment_ago_is_still_busy():
    lent, clock, _, _ = lending(Reader())
    lent.heard("pc.cpu", "WORKING 1")
    lent.heard("pc.cpu", "WORKING 0")
    clock.t += 30
    assert lent.busy("pc.cpu")
    clock.t += 31
    assert not lent.busy("pc.cpu")


def test_a_job_worker_that_does_not_answer_counts_as_having_none_and_the_model_goes_next():
    lent, clock, told, said = lending(Reader(available_gib=25), short_of_memory="stop_commands")
    run(lent, clock, LOW_FOR_S + 2)
    assert "stop" in told[-1][1]
    run(lent, clock, SETTLE_S + 20 + LOW_FOR_S + 4)
    assert lent.held() == frozenset({"pc.cpu"})


def test_critical_pressure_gives_everything_at_once():
    lent, clock, told, _ = lending(Reader(available_gib=40, pressure="critical"))
    lent.look()
    assert lent.held() == frozenset({"pc.cpu"}) and told[-1][1]["stop"]["all"] is True and told[-1][1]["take_new"] is False


def test_little_commit_left_on_windows_is_short_even_with_memory_available():
    lent, clock, told, _ = lending(Reader(available_gib=50, commit_left=1.5))
    lent.look()
    assert told[-1][1]["take_new"] is False and "promised" in told[-1][1]["why"]


def test_a_model_that_stepped_aside_stays_out_its_time_and_comes_back_after_room_has_lasted_and_jobs_never_take_its_place():
    reader = Reader(available_gib=25)
    lent, clock, told, said = lending(reader, short_of_memory="move_model")
    run(lent, clock, LOW_FOR_S + 2)
    assert lent.held() == frozenset({"pc.cpu"})
    reader.available = 25 + 16  # the model's process gone: its share is free now, and still set aside for it
    run(lent, clock, 60)
    assert abs(told[-1][1]["room_gib"] - (41 - 16 - 12.8 - 3.2)) < 0.01 and lent.held()  # the model's 16 stay its own
    reader.available = 50
    run(lent, clock, OUT_S - 60 - LOW_FOR_S)
    assert lent.held()  # its time out is not over yet
    run(lent, clock, BACK_S + 10)
    assert lent.held() == frozenset() and said[-1] == "MEMORY: pc.cpu came back"
    assert lent.status()["stepped_aside"] == {}


def test_nothing_lent_left_to_give_is_said_once():
    lent, clock, told, said = lending(Reader(available_gib=10), models={}, jobs=())
    run(lent, clock, 60)
    assert said == ["MEMORY: nothing left to give"]


def test_the_job_side_follows_the_host_and_takes_none_once_it_has_gone_quiet():
    clock = Clock()
    assert "waiting for this machine's host" in HostMemory(clock, first_word=True).not_taking()  # its host will speak
    memory = HostMemory(clock)
    assert memory.not_taking() is None and memory.room_gib() is None  # a host from before this says nothing
    memory.take(json.dumps({"seq": 1, "room_gib": 12.5, "cap_gib": None, "take_new": True, "why": None}))
    assert memory.room_gib() == 12.5 and memory.not_taking() is None
    clock.t += 121
    assert "has not said" in memory.not_taking()
    memory.take(json.dumps({"seq": 2, "room_gib": 0, "take_new": False, "why": "the system says memory is warn",
                            "stop": {"id": 3, "all": False}}))
    assert "short of memory" in memory.not_taking()
    assert memory.stop_asked() == {"id": 3, "all": False} and memory.stop_asked() is None  # taken once
    memory.take("not json")
    assert memory.room_gib() == 0


def test_the_job_stopped_for_memory_is_the_newest_that_gives_some_back():
    running = [("old", 1.0, 4.0), ("new", 9.0, 0.1), ("mid", 5.0, 2.0)]
    assert victim(running, every=False) == ["mid"]
    assert victim([("a", 1.0, 0.1), ("b", 2.0, 0.3)], every=False) == ["b"]
    assert sorted(victim(running, every=True)) == ["mid", "new", "old"]
    assert victim([], every=False) == []


def test_linux_pressure_is_read_from_the_kernels_stall_shares(tmp_path):
    (tmp_path / "pressure").mkdir()
    (tmp_path / "meminfo").write_text("MemTotal: 16000000 kB\nMemFree: 1000 kB\nMemAvailable: 8000000 kB\n")
    for some, full, said in ((1.0, 0.0, "normal"), (25.0, 2.0, "warn"), (40.0, 12.0, "critical")):
        (tmp_path / "pressure" / "memory").write_text(f"some avg10={some} avg60=0 avg300=0 total=1\n"
                                                      f"full avg10={full} avg60=0 avg300=0 total=1\n")
        r = LinuxMemory(tmp_path).now()
        assert r.pressure == said and r.waited == (some, full) and r.available_bytes == 8000000 * 1024


class Waits(Reader):
    """Linux: what the system says is told from how long programs waited for memory."""
    waited = (0.0, 0.0)

    def now(self):
        return dataclasses.replace(super().now(), pressure=LinuxMemory._pressure(self.waited), waited=self.waited)


def looks(lent, clock, reader, *steps):
    """(how long after the look before it, the share of the time programs waited) of each look."""
    for after, share in steps:
        clock.t += after
        reader.waited = (share, share)
        lent.look()


@pytest.mark.parametrize("waited", [(29.0, 29.0), (30.0, 2.0)])
def test_waiting_for_a_while_with_room_to_spare_stops_nothing_and_takes_no_new_job(waited):
    reader = Waits(available_gib=50)
    lent, clock, told, said = lending(reader)
    lent.look()
    assert told[-1][1]["take_new"] is True
    reader.waited = waited
    run(lent, clock, WAITED_FOR_S - 2)
    assert lent.held() == frozenset() and "stop" not in told[-1][1] and said == []
    assert told[-1][1]["take_new"] is False and "the system says memory is" in told[-1][1]["why"]
    reader.waited = (0.0, 0.0)
    run(lent, clock, TAKE_AGAIN_S + 4)
    assert told[-1][1]["take_new"] is True and told[-1][1]["why"] is None


@pytest.mark.parametrize("steps, held", [
    ([(1, 0), (1, 11), (1, 0), (19, 0), (1, 11), (1, 0)], False),  # two moments, 20 s apart
    ([(2, 12)] * 7, False), ([(2, 12)] * 8, True),
    ([(2, 12), (2, 8)] * 7, False), ([(2, 12), (2, 8)] * 8, True),  # up and down about the mark
    (([(2, 12)] * 7 + [(2, 0)] * 16) + [(2, 12)], True),  # 14 s, half a minute of nothing, and again
    (([(2, 12)] * 7 + [(2, 0)] * 60) + [(2, 12)] * 7, False),  # as much, two minutes later
    ([(40, 12)], False), ([(600, 12)], False), ([(40, 12), (40, 12)], True),  # one look alone is never enough
    ([(8, 12), (8, 12)], True), ([(2, 29.9)], False), ([(2, 30)], True)])
def test_what_waiting_adds_up_to_in_the_last_two_minutes_is_what_counts(steps, held):
    reader = Waits(available_gib=50)
    lent, clock, _, _ = lending(reader)
    lent.look()
    looks(lent, clock, reader, *steps)
    assert bool(lent.held()) is held


def test_nothing_comes_back_while_programs_wait():
    reader = Waits(available_gib=20)
    lent, clock, _, _ = lending(reader)
    looks(lent, clock, reader, (2, 40))
    assert lent.held()
    reader.available, reader.waited = 50, (0.0, 0.0)
    run(lent, clock, OUT_S + 60)  # it would be back a minute from here
    assert lent.held()
    looks(lent, clock, reader, (2, 12))
    reader.waited = (0.0, 0.0)
    run(lent, clock, BACK_S - 4)
    assert lent.held()
    run(lent, clock, 8)
    assert not lent.held()


# What Linux said every 2 s after a program that held nearly all of the memory had ended (percent of the last 10 s that all
# that ran waited), measured on a machine of 32 GB with 23 to 28 GiB available throughout.
AFTER_A_LARGE_PROGRAM = (9.27, 7.59, 6.21, 5.08, 4.16, 3.41, 2.79, 2.28, 1.87, 1.53, 1.25, 1.02, 0.84, 0.68, 0.56, 0.46, 0.37, 0.3)


@pytest.mark.parametrize("told, held", [(True, False), (False, True)])
def test_a_large_program_that_has_just_ended_stops_nothing(told, held):
    # half as much again as was measured, which is over the 10 that count as distress; not told how long programs waited,
    # the machine is judged by the system's word alone, and stops at once
    reader = Waits(available_gib=50)
    if not told:
        reader.now = lambda: dataclasses.replace(Waits.now(reader), waited=None)
    lent, clock, _, _ = lending(reader)
    for share in AFTER_A_LARGE_PROGRAM:
        reader.waited = (1.5 * share, 1.5 * share)
        run(lent, clock, 2)
    assert bool(lent.held()) is held


@pytest.mark.parametrize("available, after", [(50, WAITED_FOR_S + 2), (30, 2)])
def test_a_machine_that_goes_on_being_short_still_steps_aside(available, after):
    reader = Waits(available_gib=available)
    lent, clock, _, _ = lending(reader)
    for share in reversed(AFTER_A_LARGE_PROGRAM):  # as it gets worse, and is under the mark still
        reader.waited = (share, share)
        run(lent, clock, 2)
        assert lent.held() == frozenset()
    reader.waited = (25.0, 15.0)
    run(lent, clock, after)
    assert lent.held() == frozenset({"pc.cpu"})


def test_waiting_that_does_not_end_counts_whatever_is_said_to_be_available():
    # files in use all the time are counted as available: the machine can hardly move, and says 50 GiB are
    reader = Waits(available_gib=50)
    reader.waited = (90.0, 20.0)
    lent, clock, told, said = lending(reader)
    run(lent, clock, WAITED_FOR_S + 4)
    assert lent.held() == frozenset({"pc.cpu"}) and told[-1][1]["stop"]["all"] is True
    assert "50.0 GiB available" in said[-1] and "some programs waited for memory 90% of the time, all at once 20%" in said[-1]


@pytest.mark.parametrize("available", [31.9, 27.0, 5.0])
def test_waiting_where_there_is_no_room_to_spare_gives_everything_at_once_as_before(available):
    # 31.9: 12.8 are the owner's, 16 the model's, 3.2 the margin: 0.1 is lacking
    reader = Waits(available_gib=available)
    reader.waited = (40.0, 12.0)
    lent, clock, told, _ = lending(reader)
    lent.look()
    assert lent.held() == frozenset({"pc.cpu"}) and told[-1][1]["stop"]["all"] is True


def test_room_that_goes_while_programs_wait_is_not_waited_for():
    reader = Waits(available_gib=50)
    reader.waited = (40.0, 12.0)
    lent, clock, _, _ = lending(reader)
    run(lent, clock, 6)
    assert lent.held() == frozenset()
    reader.available = 20
    lent.look()
    assert lent.held() == frozenset({"pc.cpu"})


@pytest.mark.parametrize("left, held", [(30.0, False), (16.5, True)])
def test_waiting_in_a_limited_group_goes_by_what_its_limit_leaves(left, held):
    # the machine has plenty in both; 16 are the model's, and a twentieth of 40 is the limit's margin
    class Limited(Waits):
        def now(self):
            return dataclasses.replace(super().now(), limit_bytes=40 * GIB, limit_left_bytes=int(left * GIB))
    reader = Limited(available_gib=60)
    reader.waited = (40.0, 12.0)
    lent, _, _, _ = lending(reader, jobs=())
    lent.look()
    assert bool(lent.held()) is held


def test_a_limit_that_cannot_be_read_is_not_taken_for_room():
    class Limited(Waits):
        left = 30 * GIB
        known = True

        def now(self):
            r = dataclasses.replace(super().now(), room_known=self.known)
            return r if self.left is None else dataclasses.replace(r, limit_bytes=40 * GIB, limit_left_bytes=self.left)
    for left, known, held in ((30 * GIB, True, False), (30 * GIB, False, True), (None, True, True)):
        reader = Limited(available_gib=60)
        lent, clock, _, _ = lending(reader, jobs=())
        lent.look()
        reader.left, reader.known = left, known
        looks(lent, clock, reader, (2, 12))
        assert bool(lent.held()) is held, (left, known)


def test_what_a_running_model_holds_already_is_not_set_aside_twice():
    # Windows counts a model's pages in memory as not available: what it holds is out of available already.
    reader = Reader(available_gib=30, holds_gib=12)
    lent, clock, told, _ = lending(reader)
    lent.look()
    assert abs(told[-1][1]["room_gib"] - (30 - 4 - 12.8 - 3.2)) < 0.01 and told[-1][1]["take_new"] is True


def test_a_model_unit_already_stopped_for_its_owner_is_not_moved_and_jobs_go_first():
    lent, clock, told, said = lending(Reader(available_gib=25), short_of_memory="move_model", stopped=("pc.cpu",))
    run(lent, clock, LOW_FOR_S + 2)
    assert lent.held() == frozenset() and "stop" in told[-1][1]


def test_far_short_for_one_look_only_is_not_severe():
    reader = Reader(available_gib=5)
    lent, clock, told, _ = lending(reader)
    lent.look()
    assert lent.held() == frozenset() and "stop" not in told[-1][1]
    lent.look()
    assert lent.held() == frozenset({"pc.cpu"}) and told[-1][1]["stop"]["all"] is True


def test_why_memory_is_short_and_what_was_done_are_codes_with_numbers_for_the_page():
    reader = Reader(available_gib=25)
    lent, clock, told, said = lending(reader, short_of_memory="move_model")
    run(lent, clock, LOW_FOR_S + 2)
    status = lent.status()
    assert status["short"] == {"code": "below_keep", "short_gib": 3.8}
    assert status["last"]["code"] == "stepped_aside" and status["last"]["units"] == ["pc.cpu"]
    reader.pressure = "warn"
    lent.look()
    assert lent.status()["short"] == {"code": "pressure", "level": "warn"}
    reader.pressure, reader.commit_left = "normal", 1.5
    lent.look()
    assert lent.status()["short"] == {"code": "commit", "left_gib": 1.5}


def test_no_job_to_stop_moves_on_at_once_and_short_clears_as_soon_as_there_is_room():
    reader = Reader(available_gib=25)
    lent, clock, told, said = lending(reader, short_of_memory="stop_commands")
    lent.heard("pc.cpu", "WORKING 1")
    run(lent, clock, LOW_FOR_S + 2)
    stop = told[-1][1]["stop"]
    lent.heard("jobs", f"MEMORY STOPPED {stop['id']} none")
    clock.t += 1
    lent.look()
    assert lent.held() == frozenset({"pc.cpu"})  # in the same look, not after a settle
    reader.available = 50
    clock.t += 1
    lent.look()
    assert lent.status()["short"] is None and lent.status()["taking_jobs"] is False


def test_a_process_family_is_the_process_and_all_it_started():
    from fjotur.host.memory_now import family

    # 0 is its own parent (the idle process); 10 is a launcher whose child 11 started 12; 20 is not of the family.
    parents = {0: 0, 4: 0, 10: 4, 11: 10, 12: 11, 20: 4, 21: 20}
    assert sorted(family(10, parents)) == [10, 11, 12]
    assert family(10, parents)[0] == 10
    assert family(99, parents) == [99]
    assert sorted(family(0, parents)) == [0, 4, 10, 11, 12, 20, 21]


def test_a_model_outside_its_hours_leaves_its_share_to_jobs_and_comes_back_when_they_begin_once_there_is_room():
    # The mini: 64 GiB, a model lent 40 of it in its hours. A 36 GiB job fits only outside them, so it is not one
    # that would never start, and waits for them.
    reader = Reader(available_gib=60)
    lent, clock, told, said = lending(reader, models={"mini.cpu": 40 * GIB}, stopped=("mini.cpu",))
    lent.part_time = frozenset({"mini.cpu"})
    lent.look()
    assert abs(told[-1][1]["room_gib"] - (60 - 40 - 12.8 - 3.2)) < 0.01  # in its hours: its share set aside
    assert abs(told[-1][1]["most_gib"] - (64 - 12.8 - 3.2)) < 0.01
    lent.set_away({"mini.cpu"})
    lent.look()
    assert abs(told[-1][1]["room_gib"] - (60 - 12.8 - 3.2)) < 0.01 and lent.held() == frozenset()
    reader.available = 20  # a 36 GiB job runs
    lent.set_away(set())  # its hours begin: it waits for room, and the job is not stopped for it
    assert lent.held() == frozenset({"mini.cpu"}) and said[-1] == "MEMORY: mini.cpu opened: waiting for room"
    run(lent, clock, BACK_S + 60)
    assert lent.held() == frozenset({"mini.cpu"}) and told[-1][1]["take_new"] is True and "stop" not in told[-1][1]
    assert not any("stop" in word for _, word in told) and told[-1][1]["room_gib"] == 0  # no new job takes its room
    reader.available = 60  # the job is done
    run(lent, clock, BACK_S + 10)
    assert lent.held() == frozenset() and said[-1] == "MEMORY: mini.cpu came back"


def test_a_stop_says_when_and_the_numbers_it_was_made_on_to_the_jobs_and_in_the_log():
    import datetime

    noon = datetime.datetime(2026, 12, 17, 12, 0, 5).timestamp()
    lent, clock, told, said = lending(Reader(available_gib=25), wall_clock=lambda: noon)
    lent.heard("pc.cpu", "WORKING 1")
    run(lent, clock, LOW_FOR_S + 2)
    why = told[-1][1]["stop"]["why"]
    # 64 GiB: 12.8 kept for the owner, the model's 16 set aside: 25 - 12.8 - 16 = -3.8 left
    assert why == ("3.8 GiB short of what the owner keeps (at 12:00:05: 25.0 GiB available, 12.8 kept for the owner, "
                   "16.0 set aside for the model units, -3.8 left; the system says normal of its pressure)")
    lent.heard("jobs", f"MEMORY STOPPED {told[-1][1]['stop']['id']} a1")
    lent.look()
    assert said[-1] == f"MEMORY: stopped command job a1: {why}"


def test_a_model_smaller_than_what_is_lent_stays_where_the_owner_has_theirs_and_steps_aside_once_that_is_touched():
    """A Mac of 16 GiB lends 4 and keeps 4: idle, with a model of 0.6 GiB, 0.1 was said to be short, and the model was gone
    for ten minutes. By what the model can need there is room; the owner's own part is kept for them as before."""
    reader = Reader(total_gib=16, available_gib=7.9, holds_gib=0)
    lent, clock, told, said = lending(reader, models={"mac.cpu": 4 * GIB})
    run(lent, clock, 30)
    assert lent.held() == {"mac.cpu"}  # what the unit was given is not known: all that is lent is counted
    lent, clock, told, said = lending(reader, models={"mac.cpu": 4 * GIB})
    lent.files["mac.cpu"] = int(0.6 * GIB)
    run(lent, clock, 60)
    assert lent.held() == frozenset() and not said
    assert told[-1][1]["room_gib"] == 0  # none for command jobs: they are told of the room beside all that is lent
    reader.available = 5.5  # less than the owner's 4 and what the model can still take
    run(lent, clock, 30)
    assert lent.held() == {"mac.cpu"} and "short of what the owner keeps" in said[-1]
    reader.available = 7.9
    run(lent, clock, OUT_S + BACK_S + 10)
    assert lent.held() == frozenset()  # and it finds room to come back, which it never did beside all that is lent


def test_a_model_as_large_as_what_is_lent_is_counted_as_before():
    reader = Reader(total_gib=64, available_gib=28)
    for files in ({}, {"pc.cpu": 28 * GIB}, {"pc.cpu": int(15.5 * GIB)}):
        lent, clock, _, _ = lending(reader)
        lent.files.update(files)
        assert lent.needs("pc.cpu") == 16 * GIB
        run(lent, clock, 30)
        assert lent.held() == {"pc.cpu"}, files  # 28 less 16 less 12.8 is short


def test_what_a_model_takes_beyond_what_it_was_looked_to_need_is_seen_in_what_is_available():
    reader = Reader(total_gib=16, available_gib=7.0)
    lent, clock, _, _ = lending(reader, models={"mac.cpu": 4 * GIB})
    lent.files["mac.cpu"] = int(0.6 * GIB)
    reader.holds_gib = 3.5  # more than its file and what is counted for answers: nothing of it is set aside any more
    run(lent, clock, 30)
    assert lent.held() == frozenset()
    reader.available = 3.9
    run(lent, clock, 30)
    assert lent.held() == {"mac.cpu"}


def _small(available_gib, **kw):
    """An 8 GiB machine that lends its processor for a small model: 0.6 GiB of file, 1.6 set aside."""
    reader = Reader(total_gib=8, available_gib=available_gib)
    lent, clock, told, said = lending(reader, models={"mac.cpu": 5 * GIB}, jobs=(), **kw)
    lent.files["mac.cpu"] = int(0.6 * GIB)
    return reader, lent, clock, said


def test_on_a_small_machine_a_model_comes_back_with_less_than_a_margin_for_jobs_and_never_into_its_owners_share():
    reader, lent, clock, _ = _small(5.0)
    run(lent, clock, LOW_FOR_S + 2)
    assert lent.held() == {"mac.cpu"}  # 5.0 − 1.6 − 4 (its owner's) < 0
    reader.available = 6.0  # room for both, and not for the half GiB beside them
    run(lent, clock, OUT_S + BACK_S + 10)
    assert lent.held() == {"mac.cpu"} and lent.lacks_gib() == 0.1
    reader.available = 6.2  # two GiB beside them would take 7.6, which such a machine at rest does not have
    run(lent, clock, BACK_S + 10)
    assert lent.held() == frozenset() and lent.aside() is None


def test_a_model_that_has_to_go_again_soon_after_it_came_back_stays_out_longer_each_time_up_to_the_most():
    reader, lent, clock, _ = _small(5.0)

    def out_for():
        reader.available = 5.0
        run(lent, clock, LOW_FOR_S + 4)
        assert lent.held()
        reader.available, since = 7.0, clock.t
        while lent.held():
            run(lent, clock, 2)
        return clock.t - since

    times = [out_for() for _ in range(6)]
    for took, least in zip(times, (OUT_S, 2 * OUT_S, 4 * OUT_S, 8 * OUT_S, OUT_MOST_S, OUT_MOST_S), strict=True):
        assert least <= took + 10 and took <= least + BACK_S + 10, times
    run(lent, clock, STAYED_S + 10)  # it stayed: the next time is a first one again
    assert out_for() <= OUT_S + BACK_S + 10


def test_why_a_model_is_out_is_kept_after_memory_is_no_longer_short_with_when_it_is_looked_at_and_what_is_lacking():
    reader, lent, clock, _ = _small(5.0)
    run(lent, clock, LOW_FOR_S + 2)
    why = lent.why_held()
    assert "short" in why
    reader.available = 5.8
    run(lent, clock, 60)
    assert lent.short is None and lent.why_held() == why  # as it was when it went
    out = lent.aside()
    assert out["units"] == ["mac.cpu"] and out["why"]["code"] == "below_keep" and out["lacks_gib"] == 0.3
    assert 0 < out["back_after_s"] < OUT_S
    said = lent.status()["stepped_aside"]["mac.cpu"]
    assert said["why"] == out["why"] and said["lacks_gib"] == 0.3 and said["back_after_s"] == out["back_after_s"]


def test_a_model_held_out_by_the_systems_word_alone_says_so_where_nothing_is_lacking():
    reader, lent, clock, _ = _small(5.0)
    run(lent, clock, LOW_FOR_S + 2)
    reader.available, reader.pressure = 7.0, "warn"
    run(lent, clock, OUT_S + BACK_S + 10)
    out = lent.aside()
    assert out["back_after_s"] == 0 and out["lacks_gib"] == 0 and out["short"] == {"code": "pressure", "level": "warn"}


def test_settings_edited_by_hand_change_how_memory_is_lent_while_the_host_runs_and_a_mistake_changes_nothing(tmp_path):
    from fjotur.host.follow import Followed
    from fjotur.host.plan import memory_settings

    path, taken, said = tmp_path / "host.toml", [], []
    before = {"keep_free_gib": None, "lend_at_most_gib": None, "short_of_memory": "by_busy"}
    path.write_text("[yield]\nactive_seconds = 60\n")
    followed = Followed(path, memory_settings, taken.append, before, say=said.append)
    followed.look()
    assert taken == [] and said == []
    path.write_text("[yield]\nkeep_free_gib = 3\n")
    followed.look()
    followed.look()
    assert taken == [{**before, "keep_free_gib": 3.0}] and len(said) == 1
    mistakes = ("[yield]\nkeep_free_gib = -12\n", "[yield\nkeep_free_gib = 2\n", "yield = 3\n", "yield = [1]\n", "[[yield]]\nkeep_free_gib = 2\n",
                *(f"[yield]\n{key} = {value}\n" for key in ("keep_free_gib", "lend_at_most_gib")
                  for value in ("nan", "inf", "-inf", "1e308", "1" + "0" * 400, "true", '"3"')))
    for wrong in mistakes:
        path.write_text(wrong)
        followed.look()
        followed.look()
    assert len(taken) == 1 and len(said) == 1 + len(mistakes) and all(line.startswith("SETTINGS not taken") for line in said[1:])
    path.write_text("[yield]\nactive_seconds = 100\n")
    followed.look()
    assert taken[-1] == before  # taken away: its default again
def small_machine(keep_free_gib=None, available=5.0):
    """A machine of 6 GB making a pool of the smallest model: with the usual 4 GiB kept, the model is stopped."""
    reader = Reader(total_gib=5.77, available_gib=available)
    lent, clock, told, said = lending(reader, models={"small.cpu": int(1.2 * GIB)}, jobs=(), keep_free_gib=keep_free_gib)
    run(lent, clock, 10)
    assert lent.held() == {"small.cpu"}
    return reader, lent, clock, said


def test_a_model_comes_back_at_once_where_its_owner_keeps_less_and_it_fits():
    reader, lent, clock, said = small_machine()
    lent.change(keep_free_gib=2.5)  # 5.0 - 1.2 - 2.5: it fits
    assert lent.status()["stepped_aside"]["small.cpu"]["back_after_s"] == 0
    run(lent, clock, 10)
    assert lent.held() == frozenset() and said[-1] == "MEMORY: small.cpu came back"
    run(lent, clock, 1200)
    assert lent.held() == frozenset()


def test_an_amount_that_is_still_too_much_neither_brings_it_back_nor_starts_and_stops_it():
    reader, lent, clock, said = small_machine()
    before = len(said)
    lent.change(keep_free_gib=3.7)  # 5.0 - 1.2 - 3.7: a tenth of a GiB, less than it is to have
    run(lent, clock, 2000)
    assert lent.held() == {"small.cpu"} and len(said) == before
    assert lent.status()["short"] == {"code": "below_keep", "short_gib": 0.2}  # for the page to say what it waits for
    lent.change(keep_free_gib=3.9)
    lent.change(keep_free_gib=3.8)  # just as much as there is, and nothing to spare
    run(lent, clock, 10)
    assert lent.status()["short"] == {"code": "below_keep", "short_gib": 0.3} and lent.held()
    lent.change(keep_free_gib=3.7)
    reader.available = 5.3  # its owner closed a program: their word still stands
    run(lent, clock, 10)
    assert lent.held() == frozenset()


@pytest.mark.parametrize("available", [3.51, 3.55, 3.6, 3.66, 3.69])
def test_keeping_as_much_less_as_is_said_to_be_short_brings_a_stopped_model_back(available):
    """It was told 0.2 GiB, kept 0.2 less and waited for nothing: what is to be spare besides was not in what was said."""
    reader, lent, clock, said = small_machine(keep_free_gib=2.5, available=available)
    lacks = lent.lacks_gib()
    lent.change(keep_free_gib=round(2.5 - lacks, 1))
    run(lent, clock, 20)
    assert lent.held() == frozenset()
    # and so does what is said after a first step that was too small
    reader, lent, clock, said = small_machine(keep_free_gib=2.5, available=available)
    lent.change(keep_free_gib=2.4)
    run(lent, clock, 20)
    if lent.held():
        lent.change(keep_free_gib=round(2.4 - lent.status()["short"]["short_gib"], 1))
        run(lent, clock, 20)
    assert lent.held() == frozenset()


def test_its_owner_s_word_holds_once_and_the_usual_waits_after_that():
    reader, lent, clock, said = small_machine()
    lent.change(keep_free_gib=2.5)
    run(lent, clock, 10)
    reader.available = 3.0  # short again: another program took it
    run(lent, clock, 40)
    assert lent.held() == {"small.cpu"}
    reader.available = 5.0
    run(lent, clock, OUT_S + BACK_S + 60)
    assert lent.held() == {"small.cpu"}  # with 1.3 GiB to spare: it went again soon after it came back, so it stays out twice as long
    run(lent, clock, OUT_S)
    assert lent.held() == frozenset()


def test_keeping_more_or_as_much_or_lending_otherwise_is_no_word_to_come_back():
    reader, lent, clock, said = small_machine(keep_free_gib=4.0)
    for change in ({"keep_free_gib": 4.0}, {"keep_free_gib": 4.5}, {"lend_at_most_gib": 3.0}, {"short_of_memory": "move_model"}):
        lent.change(**change)
        run(lent, clock, 60)
        assert lent.held() == {"small.cpu"}, change


def test_the_usual_kept_again_in_place_of_a_larger_amount_is_keeping_less():
    reader, lent, clock, said = small_machine(keep_free_gib=5.0, available=5.6)
    lent.change(keep_free_gib=None)  # 4 GiB, the default: 5.6 - 1.2 - 4 is 0.4
    run(lent, clock, 10)
    assert lent.held() == frozenset()


def test_keeping_more_again_takes_the_word_back():
    reader, lent, clock, said = small_machine()
    lent.change(keep_free_gib=3.7)  # not enough yet
    lent.change(keep_free_gib=4.0)
    reader.available = 5.6  # 0.4 GiB to spare: enough at its owner's word, and not without it
    run(lent, clock, OUT_S + BACK_S + 60)
    assert lent.held() == {"small.cpu"} and lent.status()["stepped_aside"]["small.cpu"]["back_after_s"] == 0  # its ten minutes are over


def test_keeping_less_gives_a_memory_limit_no_more_room_and_the_page_is_told_so():
    """Found by simulation: under a limit the model came back at its owner's word, and went again 16 seconds later."""
    import dataclasses

    class Limited(Reader):
        limit, others = 32.0, 21.6  # what else runs in the group holds that much of its limit

        def now(self):
            left = self.limit - self.others - (0.0 if lent.held() else 10.0)
            return dataclasses.replace(super().now(), limit_bytes=int(self.limit * GIB), limit_left_bytes=int(left * GIB))

        def holds_with_all_it_started(self, pid):
            return 0

    reader = Limited(total_gib=64, available_gib=44, holds_gib=10.0)
    lent, clock, told, said = lending(reader, models={"box.cpu": 10 * GIB}, jobs=(), keep_free_gib=4.0)
    run(lent, clock, 30)
    assert lent.held() == {"box.cpu"}
    for keep in (3.0, 2.0, 1.0):
        lent.change(keep_free_gib=keep)
        run(lent, clock, 200)
        assert lent.held() == {"box.cpu"} and lent.status()["short"] == {"code": "limit", "short_gib": 1.2, "limit_gib": 32.0}
    reader.others = 20.0  # what else ran there ended: the limit has its twentieth beside the model
    run(lent, clock, 10)
    assert lent.held() == frozenset()


def test_a_machine_of_8_gb_as_measured_after_its_owner_kept_less_and_its_host_was_started_again():
    """Joined with 2 GiB lent and the 0.5B, five pages open. Keeping 2, a hair was missing for the word of its owner to bring it
    back; the host was started again, tried once, and had to stop it: from then on what every stopped model waits for."""
    def started(available):
        reader = Reader(total_gib=8, available_gib=available, holds_gib=0)
        lent, clock, _, said = lending(reader, models={"b.cpu": 2 * GIB}, keep_free_gib=3)
        lent.files["b.cpu"] = 637161984
        return reader, lent, clock, said

    reader, lent, clock, said = started(3.79)
    run(lent, clock, 10)
    assert lent.held() == {"b.cpu"}
    lent.change(keep_free_gib=2)
    run(lent, clock, 90)
    assert lent.held() == {"b.cpu"} and lent.status()["short"] == {"code": "below_keep", "short_gib": 0.1}  # 0.2 over, and 0.25 asked

    reader, lent, clock, said = started(3.48)  # started again, by the settings as they are now
    lent.keep_free_gib = 2
    run(lent, clock, 10)
    assert lent.held() == {"b.cpu"} and "0.2 GiB short" in said[-1]  # (0.11)
    reader.available = 3.63
    run(lent, clock, 30)
    out = lent.status()["stepped_aside"]["b.cpu"]
    assert lent.status()["short"] is None and out["lacks_gib"] == 0.5 and out["back_after_s"] > 500  # not short, and what it waits for is said
    lent.change(keep_free_gib=1.5)  # each time its owner keeps less it is tried at once
    run(lent, clock, LOW_FOR_S + 4)
    assert lent.held() == frozenset() and "came back" in said[-1]


SMALL, SMALL_TAKES = 637161984, int(1.2 * GIB)


def test_a_unit_is_given_what_its_model_takes_where_all_it_is_lent_does_not_fit_and_stays_so_while_it_runs():
    reader = Reader(total_gib=8, available_gib=3.79, holds_gib=0)
    lent, clock, _, said = lending(reader, models={"b.cpu": 2 * GIB}, keep_free_gib=2)
    assert lent.given("b.cpu", None) == 2 * GIB  # nothing to run yet
    assert lent.given("b.cpu", SMALL, SMALL_TAKES) == SMALL_TAKES == lent.needs("b.cpu")  # 3.8 less 2 kept and 0.5 to come back: 1.3, not 1.6
    reader.available = 3.48  # as measured once it ran, where all that was lent was 0.1 short
    run(lent, clock, 60)
    assert lent.held() == frozenset() and not said
    reader.available = 7.5
    assert lent.given("b.cpu", SMALL, SMALL_TAKES) == SMALL_TAKES  # not started again for memory that came free
    assert lent.given("b.cpu", 6 * GIB, 7 * GIB) == 2 * GIB == lent.needs("b.cpu")  # a larger model: no more than its owner said
    roomy, _, _, _ = lending(Reader(total_gib=8, available_gib=6), models={"b.cpu": 2 * GIB}, keep_free_gib=2)
    assert roomy.given("b.cpu", SMALL, SMALL_TAKES) == 2 * GIB
    assert roomy.given("b.cpu", SMALL, None) == 2 * GIB


def test_a_unit_that_had_to_go_for_memory_comes_back_with_what_its_model_takes():
    reader = Reader(total_gib=8, available_gib=6, holds_gib=0)
    lent, clock, _, _ = lending(reader, models={"b.cpu": 2 * GIB}, keep_free_gib=2)
    assert lent.given("b.cpu", SMALL, SMALL_TAKES) == 2 * GIB
    reader.available = 3.4
    run(lent, clock, 20)
    assert lent.held() == {"b.cpu"} and lent.given("b.cpu", SMALL, SMALL_TAKES) == SMALL_TAKES
    reader.available = 3.75  # 0.55 beside 2 and 1.2; with 1.6 it would have waited for more
    run(lent, clock, OUT_S + BACK_S + 10)
    assert lent.held() == frozenset()


def test_a_unit_is_given_all_it_is_lent_where_memory_cannot_be_read():
    class Unreadable(Reader):
        def now(self):
            raise OSError("no reading")
    lent, _, _, _ = lending(Unreadable(), models={"b.cpu": 2 * GIB})
    assert lent.given("b.cpu", SMALL, SMALL_TAKES) == 2 * GIB


def test_the_words_a_unit_is_started_with_say_what_it_is_given():
    from fjotur.host.__main__ import with_memory

    words = ("--name", "b.cpu", "--memory-gib", "2", "--join", "driver.example:47311")
    assert with_memory(words, 2 * GIB) is words
    assert with_memory(words, SMALL_TAKES) == ("--name", "b.cpu", "--memory-gib", "1.2", "--join", "driver.example:47311")
