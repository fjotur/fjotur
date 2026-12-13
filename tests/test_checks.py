import pytest

from fjotur.checks import Earned, Fixed


def test_a_fixed_share_is_the_same_whoever_wrote_it_and_whatever_was_found():
    rate = Fixed(0.2)
    rate.found(["a"], "b", "disagree")
    assert rate.share(["a"]) == rate.share(["z", "y"]) == 0.2


def test_a_device_is_checked_every_time_until_it_has_agreed_enough_times_in_a_row():
    rate = Earned(floor=0.05, trust_after=10)
    for _ in range(9):
        assert rate.share(["a"]) == 1.0
        rate.found(["a"], "b", "agree")
    assert rate.share(["a"]) == 1.0
    rate.found(["a"], "b", "agree")
    assert rate.share(["a"]) == pytest.approx(0.1)  # ten in a row: one in ten, as BOINC
    for _ in range(10):
        rate.found(["a"], "b", "agree")
    assert rate.share(["a"]) == pytest.approx(0.05)
    for _ in range(100):
        rate.found(["a"], "b", "agree")
    assert rate.share(["a"]) == 0.05  # never under the floor
    assert rate.in_a_row("b") == 0  # checking is not agreeing: only the writers earn


def test_an_answer_is_checked_as_often_as_its_least_trusted_writer():
    rate = Earned(floor=0.01, trust_after=2)
    for _ in range(4):
        rate.found(["a"], "c", "agree")
    assert rate.share(["a"]) == pytest.approx(0.25)
    assert rate.share(["a", "b"]) == 1.0  # b has no record
    assert rate.share([]) == 1.0


def test_a_disagreement_starts_everyone_in_it_again_and_undecided_changes_nothing():
    rate = Earned(floor=0.01, trust_after=2)
    for _ in range(5):
        rate.found(["a", "b"], "c", "agree")
        rate.found(["c"], "a", "agree")
    rate.found(["a"], "c", "undecided")
    assert (rate.in_a_row("a"), rate.in_a_row("c")) == (5, 5)
    rate.found(["a"], "c", "disagree")  # which of the two is wrong is not known: neither is trusted
    assert (rate.in_a_row("a"), rate.in_a_row("b"), rate.in_a_row("c")) == (0, 5, 0)
    assert rate.share(["a"]) == rate.share(["c"]) == 1.0


def test_odd_settings_are_refused():
    with pytest.raises(ValueError):
        Earned(floor=1.5)
    with pytest.raises(ValueError):
        Earned(trust_after=0)
