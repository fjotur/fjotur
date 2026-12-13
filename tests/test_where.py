"""Where the meeting point is: given once, or looked up on the home network and looked up again when it has moved."""

import pytest
from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.where import Found, Given

SECRET = b"a secret only these tests know"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_an_address_given_is_used_as_it_is():
    where = Given(("10.0.0.2", 47311))
    where.failed(("10.0.0.2", 47311))
    assert where.now() == ("10.0.0.2", 47311) and str(where) == "10.0.0.2:47311"


def test_an_address_found_is_kept_and_looked_up_again_only_after_it_failed_and_not_too_often():
    clock, asked, answers, told = Clock(), [], [("192.168.1.5", 47311)], []

    def find():
        asked.append(clock.now)
        return answers[-1]

    where = Found(find, ("192.168.1.9", 47311), every=10.0, clock=clock, told=told.append)
    assert where.now() == ("192.168.1.5", 47311) and told == [("192.168.1.5", 47311)]  # looked up at the first use
    assert where.now() == ("192.168.1.5", 47311) and len(asked) == 1  # and kept
    where.failed(("192.168.1.9", 47311))  # an address it no longer gives: nothing changes
    where.now()
    assert len(asked) == 1
    answers.append(("192.168.1.7", 47311))  # the router gave the driver another address
    where.failed(("192.168.1.5", 47311))
    clock.now = 5.0
    assert where.now() == ("192.168.1.5", 47311) and len(asked) == 1  # not again so soon after the last look
    clock.now = 10.0
    assert where.now() == ("192.168.1.7", 47311) and len(asked) == 2 and told[-1] == ("192.168.1.7", 47311)


def test_while_nothing_is_found_the_address_kept_from_before_is_used():
    clock = Clock()
    where = Found(lambda: None, ("192.168.1.9", 47311), clock=clock)
    assert where.now() == ("192.168.1.9", 47311)
    failing = Found(lambda: 1 / 0, ("192.168.1.9", 47311), clock=clock)  # a look-up that breaks finds nothing
    assert failing.now() == ("192.168.1.9", 47311)


def test_a_device_follows_the_meeting_point_to_where_it_is_found_now():
    from fjotur.transport import AgentServer, MeetingPoint

    if not hasattr(__import__("ssl").SSLContext, "set_psk_server_callback"):
        pytest.skip("this Python cannot do pre-shared-key TLS")
    first = MeetingPoint(SECRET)
    here = {"at": first.address}
    agent = DeviceAgent("d", FakeEngine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=Found(lambda: here["at"], first.address, every=0.0), spare=1)
    second = None
    try:
        assert first.came("d", 5)
        first.close()  # the driver went away and came back at another address
        second = MeetingPoint(SECRET)
        here["at"] = second.address
        assert second.came("d", 10)
    finally:
        server.close()
        first.close()
        if second is not None:
            second.close()
