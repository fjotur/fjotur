from fjotur.front import LOCAL, link_between
from fjotur.place import Link


def test_two_that_reach_each_other_directly_hand_off_over_the_loopback():
    trips = {"pc.card": 0.3, "pc.cpu": 0.3, "mini": 0.1}
    direct = {"pc.card": {"pc.cpu"}, "pc.cpu": {"pc.card"}}.get
    assert link_between("pc.card", "pc.cpu", trips, 1.0, lambda n: direct(n) or (), "now")[0] == LOCAL
    assert link_between("pc.card", "mini", trips, 1.0, lambda n: direct(n) or (), "now")[0] == Link(1.0, 0.4)


def test_one_side_saying_so_is_not_enough():
    trips = {"a": 0.3, "b": 0.3}
    assert link_between("a", "b", trips, 1.0, lambda n: {"b"} if n == "a" else (), "now")[0] == Link(1.0, 0.6)
