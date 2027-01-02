"""The first start of a model since its host began waits where memory is short (``memory.Lending.about_to_start``), in place
of a start and a stop some seconds later; and keeps no machine from starting it on which it would run on."""

import dataclasses

import pytest

from fjotur.host.memory import FIRST_ROOM_S, GIB, LOW_FOR_S, OUT_S, Lending
from fjotur.host.no_pool import waits_for

from test_host_memory import Clock, Reader

UNIT = "small.cpu"


class Host:
    """What the host does with a unit whose model is ready, a look every two seconds: it starts it unless it is held."""

    def __init__(self, total, available, keep=None, holds=0.06, lent=1.2):
        self.reader, self.clock, self.said, self.process, self.starts = Reader(total_gib=total, available_gib=available, holds_gib=holds), Clock(), [], None, []
        self.lent = Lending(self.reader, {UNIT: int(lent * GIB)}, (), lambda *_: True, lambda name: self.process, keep_free_gib=keep, clock=self.clock, say=self.said.append,
                            advise=lambda r, takes, kept: (found := waits_for(r, takes, kept)) and dataclasses.asdict(found))

    def goes_on(self, seconds, available=None):
        if available is not None:
            self.reader.available = available
        for _ in range(int(seconds / 2)):
            if self.process is None:
                self.lent.about_to_start(UNIT)
            self.lent.look()
            if UNIT in self.lent.held():
                self.process = None
            elif self.process is None:
                self.process = 4242
                self.starts.append(self.clock.t)
            self.clock.t += 2
        return self


def test_a_mac_with_8_gb_just_started_starts_its_model_at_once_with_just_enough():
    host = Host(8, 2.81, keep=1.5).goes_on(2)
    assert host.starts == [1000.0] and not host.lent.held() and host.lent.aside() is None
    host.goes_on(600)
    assert len(host.starts) == 1 and not host.said


def test_a_model_that_memory_is_short_for_is_not_started_and_starts_by_itself_within_a_minute_of_there_being_just_enough():
    host = Host(8, 3.5, keep=3).goes_on(120)
    assert not host.starts and host.lent.held() == {UNIT} and host.lent.why_held() == "waiting for enough memory to start"
    waits = host.lent.status()["stepped_aside"][UNIT]
    assert waits["not_started"] and waits["lacks_gib"] == 1.2 and waits["back_after_s"] == 0
    assert host.lent.aside() == {"units": [UNIT], **{k: v for k, v in waits.items() if k != "for_s"}}
    assert len(host.said) == 1 and "waits to start" in host.said[0] and host.lent.status()["last"]["code"] == "waits_to_start"  # nothing else: none runs to be stopped
    enough = host.clock.t
    host.goes_on(120, available=4.21)  # nothing over is asked for, and none of the ten minutes of one that stepped aside
    assert len(host.starts) == 1 and FIRST_ROOM_S <= host.starts[0] - enough < 60 and not host.lent.held() and host.lent.aside() is None


@pytest.mark.parametrize("total, room", [(8, 0.5), (16, 0.5), (32, 0.8), (64, 1.0)])
def test_what_is_said_to_be_lacking_is_what_it_takes_to_run_on_and_one_figure_wherever_it_is_said(total, room):
    """With only what it takes to start freed it may be stopped again soon; it starts as soon as there is that much all the same."""
    host = Host(total, 10.0, keep=9.9).goes_on(20)
    status = host.lent.status()
    lacks = status["stepped_aside"][UNIT]["lacks_gib"]
    assert lacks == pytest.approx(9.9 + 1.2 + room - 10.0, abs=0.051)
    assert {status["short"]["short_gib"], status["stepped_aside"][UNIT]["short"]["short_gib"], host.lent.aside()["lacks_gib"],
            host.lent.aside()["shortage"]["lacks_gib"]} == {lacks} and f"{lacks:.1f} GiB more has to be free" in host.said[0]
    sooner = Host(total, 10.0, keep=9.9).goes_on(20).goes_on(60, available=11.11)
    assert len(sooner.starts) == 1
    host.goes_on(60, available=10.0 + lacks)
    host.goes_on(600, available=10.0 + lacks - 0.43)
    assert len(host.starts) == 1 and not host.lent.held()


def test_what_is_lacking_and_how_much_less_to_keep_are_the_figures_said_and_keeping_that_starts_it():
    host = Host(8, 3.5, keep=3).goes_on(20)
    said = host.lent.aside()["shortage"]
    assert (said["lacks_gib"], said["keep_free_gib"], said["effect"], said["closing_helps"]) == (1.2, 1.8, "slow", True)
    host.lent.change(keep_free_gib=said["keep_free_gib"])
    host.goes_on(60)
    assert len(host.starts) == 1
    host.goes_on(600, available=3.05)  # and goes on, with as much less free as was seen to go within half a minute
    assert len(host.starts) == 1 and not host.lent.held()
    assert Host(8, 4.0, keep=3).goes_on(20).lent.aside()["shortage"]["effect"] == "stops"
    assert Host(8, 3.21, keep=3).goes_on(20).lent.aside()["shortage"]["keep_free_gib"] == 1.5
    for available in (3.19, 2.95):  # too little to leave that over beside the least that may be asked: only closing programs is said
        said = Host(8, available, keep=3).goes_on(20).lent.aside()["shortage"]
        assert said["keep_free_gib"] is None and said["effect"] is None and said["closing_helps"]


# Free memory as a virtual Mac with 8 GB had it, 3 GiB kept, a reading each 2 s: the model was started some time before them,
# with 0.7 too little free as its host began, and stopped at the end of them.
RECORDED = [4.35, 4.36, 4.28, 4.24, 4.25, 4.21, 4.21, 4.21, 4.19, 4.21, 4.16, 4.12, 4.13, 4.07, 4.18, 4.15, 4.15, 4.14, 4.15, 4.15, 4.04, 4.04, 4.05, 4.09,
            4.09, 4.09, 4.08, 4.09, 4.06, 4.04, 4.05]


def test_the_recorded_start_that_was_stopped_again_is_not_made():
    host = Host(8, 3.5, keep=3).goes_on(16)
    for available in RECORDED:
        host.goes_on(2, available=available)
    assert not host.starts and host.lent.held() == {UNIT} and not any("stepped aside" in line for line in host.said)


@pytest.mark.parametrize("total, keep", [(6, 3.0), (8, 1.5), (8, None), (16, None), (32, None)])
@pytest.mark.parametrize("over", [0.0, 0.05, 0.3])
def test_a_machine_whose_model_ran_on_with_less_to_spare_than_a_new_pool_is_told_to_have_starts_it_after_an_update(total, keep, over):
    kept = Lending(Reader(), {}, (), lambda *_: True, keep_free_gib=keep).keep_bytes(int(total * GIB)) / GIB
    host = Host(total, kept + 1.2 + over + 0.001, keep=keep).goes_on(3600)
    assert len(host.starts) == 1 and host.starts[0] == 1000.0 and not host.said


@pytest.mark.parametrize("begins_low", [False, True])
def test_a_machine_that_is_short_for_moments_all_the_time_and_never_stopped_its_model_starts_it_too(begins_low):
    """Short for 4 s of every 10: too briefly for a model that runs to be stopped, so it is not kept from starting either."""
    host, enough, short = Host(8, 4.25, keep=3), 4.25, 4.1
    for _ in range(12):
        for seconds, available in ((4, short), (6, enough)) if begins_low else ((6, enough), (4, short)):
            host.goes_on(seconds, available)
    assert len(host.starts) == 1 and host.starts[0] - 1000 < 60 and not any("stepped aside" in line for line in host.said)


def test_once_started_it_steps_aside_and_comes_back_by_the_usual_rule_and_a_new_process_is_not_looked_at_as_a_first_start():
    host = Host(8, 4.5, keep=3).goes_on(20)
    host.process = None  # it ended by itself, and is started again while memory is short for a moment
    host.goes_on(LOW_FOR_S - 2, available=4.1)
    assert len(host.starts) == 2
    host.goes_on(20)
    aside = host.lent.aside()
    assert "not_started" not in aside and aside["back_after_s"] > OUT_S - 60


def test_a_first_start_waits_while_the_system_itself_calls_memory_tight_and_no_figure_is_said_that_is_not_lacking():
    host = Host(8, 6.0, keep=3)
    host.reader.pressure = "warn"
    waits = host.goes_on(60).lent.aside()
    assert not host.starts and waits["lacks_gib"] == 0.0 and waits["short"] == {"code": "pressure", "level": "warn"} and waits["shortage"] is None
    host.reader.pressure = "normal"
    assert len(host.goes_on(60).starts) == 1


def test_what_waits_to_start_is_said_alike_by_the_commands_and_at_once_to_whoever_asks_the_pool():
    from fjotur.app import cannot_start, memory_waits
    from fjotur.front import aside_briefly

    host = Host(8, 3.5, keep=3).goes_on(20)

    def status():
        return {"yielding": {"held": True, "for": "memory"}, "processes": {UNIT: {"state": "held"}}, "yield": {"memory": host.lent.status()}}

    words = memory_waits(host.lent.status()["stepped_aside"][UNIT])
    assert words == ("not started yet: 1.2 GiB of memory short. The model starts by itself once there is enough. You can close some programs, or lower "
                     "\"Keep for myself\" to 1.8 GiB on this computer's page (`fjotur open`); your computer may slow down.")
    assert memory_waits({"not_started": True, "lacks_gib": 0.7, "short": {}, "shortage": None}).endswith("You can close some programs.")
    assert cannot_start(status(), None) == "memory"
    brief = aside_briefly({"small": {"for": "memory", **host.lent.aside()}})
    assert "has not started" in brief and "small" not in brief and "0.7" not in brief and " min" not in brief
    host.goes_on(10, available=4.3)
    assert "If it stays that way for a minute, the model starts" in memory_waits(host.lent.status()["stepped_aside"][UNIT]) and cannot_start(status(), None) is None
