import datetime as dt

import pytest

from fjotur.host.hours import GRACE_S, Hours, Schedule, Working

TZ = dt.timezone(dt.timedelta(hours=8))


def at(hour, minute=0, day=16):
    return dt.datetime(2026, 12, day, hour, minute, tzinfo=TZ)


def test_hours_are_a_daily_window_that_may_run_past_midnight_and_end_at_24():
    day = Hours("08:00-24:00")
    assert str(day) == "08:00-24:00"
    assert not day.open_at(at(7, 59)) and day.open_at(at(8)) and day.open_at(at(23, 59)) and not day.open_at(at(0))
    assert day.next_close(at(12)) == at(0, day=17) and day.next_open(at(12)) == at(8, day=17)
    assert day.next_open(at(1)) == at(8) and day.last_close(at(1)) == at(0)
    night = Hours("22:00-7:30")
    assert str(night) == "22:00-07:30"
    assert night.open_at(at(23)) and night.open_at(at(3)) and not night.open_at(at(7, 30)) and not night.open_at(at(12))
    assert night.next_close(at(23)) == at(7, 30, day=17) and night.next_open(at(12)) == at(22)
    for wrong in ("8-24", "08:00-24:30", "25:00-01:00", "08:00-08:00", "00:00-24:00", None):
        with pytest.raises(ValueError):
            Hours(wrong)


def test_a_unit_is_held_after_its_close_once_it_no_longer_answers_or_after_the_grace_and_let_go_when_it_opens():
    now, busy, said = [at(23, 50)], {"mini.cpu": False}, []
    schedule = Schedule({"mini.cpu": Hours("08:00-24:00")}, lambda: now[0], lambda w: busy[w], say=said.append)
    assert schedule.look() == frozenset()
    told = schedule.said("mini.cpu")
    assert told == {"hours": "08:00-24:00", "open": True, "closes_at": at(0, day=17).timestamp(), "opens_at": at(8, day=17).timestamp()}
    now[0], busy["mini.cpu"] = at(0, 5, day=17), True  # closed, still answering: lent a while longer, said as open
    assert schedule.look() == frozenset()
    assert schedule.said("mini.cpu")["open"] is True and schedule.said("mini.cpu")["closes_at"] == at(0, day=17).timestamp()
    now[0] = at(0, day=17) + dt.timedelta(seconds=GRACE_S)  # the grace is over: held all the same
    assert schedule.look() == frozenset({"mini.cpu"}) and "after the grace" in said[-1]
    assert schedule.said("mini.cpu") == {"hours": "08:00-24:00", "open": False, "closes_at": None, "opens_at": at(8, day=17).timestamp()}
    assert schedule.why() == "outside its hours (08:00-24:00)"
    now[0] = at(8, day=17)
    assert schedule.look() == frozenset() and said[-1].startswith("HOURS: mini.cpu opens")
    now[0], busy["mini.cpu"] = at(0, 1, day=18), False  # closed, and answering nothing: held at once
    assert schedule.look() == frozenset({"mini.cpu"})
    schedule.change("mini.cpu", None)  # given no hours any more: lent all day
    assert schedule.look() == frozenset() and schedule.said("mini.cpu") == {}


def test_a_unit_is_answering_while_it_says_it_works_and_for_a_while_after():
    clock = [0.0]
    working = Working(lambda: clock[0], busy_s=60)
    assert not working.busy("u")
    working.heard("u", "WORKING 2")
    assert working.busy("u")
    clock[0] = 10.0
    working.heard("u", "WORKING 0")
    clock[0] = 69.0
    assert working.busy("u")
    clock[0] = 71.0
    assert not working.busy("u")


def test_the_settings_give_a_unit_its_hours_and_refuse_hours_that_are_not_a_window():
    from fjotur.host.plan import read_settings

    base = 'machine = "mini"\njoin = "127.0.0.1:1"\nweights = ["m"]\n[[unit]]\nname = "cpu"\nengine = "whole"\nmemory_gib = 40\n'
    assert read_settings(base + 'hours = "8:00-24:00"\n').units[0].hours == "08:00-24:00"
    assert read_settings(base).units[0].hours is None
    with pytest.raises(ValueError, match="HH:MM-HH:MM"):
        read_settings(base + 'hours = "daytime"\n')


def test_the_folder_of_whole_models_may_be_written_from_the_home_folder():
    import os

    from fjotur.host.plan import read_settings

    text = 'machine = "mini"\njoin = "127.0.0.1:1"\nweights = ["m"]\nwhole_models = "~/fjotur/models/whole"\n'
    assert read_settings(text).whole_models == os.path.join(os.path.expanduser("~"), "fjotur", "models", "whole")
