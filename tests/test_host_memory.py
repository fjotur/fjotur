import json

from fjotur.host.memory import BACK_S, GIB, LOW_FOR_S, OUT_S, SETTLE_S, Lending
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
        assert r.pressure == said and r.available_bytes == 8000000 * 1024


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


def small_machine(keep_free_gib=None, available=5.0):
    """A machine of 6 GB making a pool of the smallest model: with the usual 4 GiB kept, the model is stopped."""
    reader = Reader(total_gib=5.77, available_gib=available)
    lent, clock, told, said = lending(reader, models={"small.cpu": int(1.2 * GIB)}, jobs=(), keep_free_gib=keep_free_gib)
    run(lent, clock, 10)
    assert lent.held() == {"small.cpu"}
    return reader, lent, clock, said


def test_a_model_comes_back_at_once_where_its_owner_keeps_less_and_it_fits():
    reader, lent, clock, said = small_machine()
    lent.change(keep_free_gib=2.5)  # 5.0 - 1.2 - 2.5: fits, and never by the usual margin of 2 GiB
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
    assert lent.status()["short"] == {"code": "below_keep", "short_gib": 0.1}  # for the page to say what it waits for
    lent.change(keep_free_gib=3.9)
    lent.change(keep_free_gib=3.8)  # just as much as there is, and nothing to spare
    run(lent, clock, 10)
    assert lent.status()["short"] == {"code": "below_keep", "short_gib": 0.2} and lent.held()
    lent.change(keep_free_gib=3.7)
    reader.available = 5.3  # its owner closed a program: their word still stands
    run(lent, clock, 10)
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
    assert lent.held() == {"small.cpu"}  # 1.3 GiB to spare, and the margin is 2: as it was before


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
    reader.available = 6.0  # 0.8 GiB to spare: enough at its owner's word, and not by the usual margin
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
