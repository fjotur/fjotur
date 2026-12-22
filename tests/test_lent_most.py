import datetime as dt

from fjotur.host.hours import Hours, Schedule
from fjotur.host.lent_most import lent_most

GIB = 2**30
TAIPEI = dt.timezone(dt.timedelta(hours=8))


def at(hour, minute=0):
    return dt.datetime(2026, 12, 22, hour, minute, tzinfo=TAIPEI)


def unit(gib, when, hours=None, **more):
    """A unit as its host reports it at ``when``."""
    said = Schedule({"u": Hours(hours)}, lambda: when, lambda worker: False).said("u") if hours else {}
    return {"memory_bytes": gib * GIB, "does": "model", **said, **more}


def pool(when, *units, **machine):
    return {f"m{n}": {"units": {f"m{n}.cpu": u}, **machine} for n, u in enumerate(units)}


def most(when, machines):
    return lent_most(machines, when.timestamp())


def test_units_lent_all_day_are_the_most_already():
    when = at(12)
    assert most(when, pool(when, unit(16, when), unit(11, when))) == {"bytes": 27 * GIB, "from": None, "until": None}


def test_a_unit_that_opens_in_the_evening_says_from_when_until_when():
    when = at(12)
    found = most(when, pool(when, unit(27, when), unit(26, when, "18:00-24:00")))
    assert found == {"bytes": 53 * GIB, "from": at(18).timestamp(), "until": at(18).timestamp() + 6 * 3600}


def test_within_its_hours_the_most_is_now():
    when = at(20)
    found = most(when, pool(when, unit(27, when), unit(26, when, "18:00-24:00")))
    assert found == {"bytes": 53 * GIB, "from": None, "until": at(18).timestamp() + 6 * 3600}


def test_hours_past_midnight_count_on_both_sides_of_it():
    for when in (at(23), at(3)):
        found = most(when, pool(when, unit(8, when, "22:00-07:00"), unit(4, when)))
        assert found["bytes"] == 12 * GIB and found["from"] is None
        assert dt.datetime.fromtimestamp(found["until"], TAIPEI).hour == 7


def test_units_whose_hours_never_meet_are_not_added_up():
    when = at(12)
    found = most(when, pool(when, unit(20, when, "08:00-16:00"), unit(30, when, "18:00-22:00")))
    assert found == {"bytes": 30 * GIB, "from": at(18).timestamp(), "until": at(22).timestamp()}


def test_of_two_times_alike_the_first_is_said():
    when = at(12)
    found = most(when, pool(when, unit(10, when, "20:00-21:00"), unit(10, when, "14:00-15:00")))
    assert found == {"bytes": 10 * GIB, "from": at(14).timestamp(), "until": at(15).timestamp()}


def test_what_is_not_lent_to_a_model_is_not_counted():
    when = at(12)
    lent = pool(when, unit(8, when), unit(33, when, does="commands"))
    paused = {"p": {"paused": True, "units": {"p.cpu": unit(64, when)}}}
    someone_elses = {"s": {"role": "supplier", "units": {"s.cpu": unit(64, when)}}}
    gone = {"g": {"reported_at": when.timestamp() - 46, "units": {"g.cpu": unit(64, when)}}}
    assert most(when, {**lent, **paused, **someone_elses, **gone})["bytes"] == 8 * GIB
    assert most(when, pool(when, unit(8, when), reported_at=when.timestamp() - 44))["bytes"] == 8 * GIB


def test_a_unit_held_for_its_owner_is_counted():
    when = at(12)
    assert most(when, pool(when, unit(8, when, state="held")))["bytes"] == 8 * GIB


def test_not_known_is_said_as_nothing():
    when = at(12)
    assert most(when, {}) is None
    assert most(when, {"m": {}}) is None
    assert most(when, pool(when, {"does": "model"})) is None
    assert most(when, pool(when, {**unit(8, when), "hours": "nonsense", "opens_at": 0})) is None
