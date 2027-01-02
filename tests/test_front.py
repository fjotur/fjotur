"""Bringing a pool of devices up: they come to a meeting point, are
surveyed, the model is placed over them, and the queue answers."""

import pytest
from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.assemble import NotAssembled
from fjotur.contract import ChunkRef, Slot
from fjotur.coordinate import generate
from fjotur.dispatch import HelpTheWaiting
from fjotur.front import bring_up
from fjotur.place import NoPlacement
from fjotur.transport import AgentServer, MeetingPoint

if not hasattr(__import__("ssl").SSLContext, "set_psk_server_callback"):
    pytest.skip("this Python cannot do pre-shared-key TLS", allow_module_level=True)

SECRET, WHOLE, PROMPT = b"a secret only these tests know", ChunkRef("m"), [5, 6, 7]
# How long a device that is coming may take to be here: on a machine busy with other work (other tests, other
# sessions) a device joins and answers in seconds, not the tenths these tests take when the machine is quiet.
# Waited for only until it is here.
ARRIVAL = 10


def alone(n=8):
    reference = DeviceAgent("ref", FakeEngine(), 1000)
    reference.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    return list(generate([(reference, WHOLE)], "r", PROMPT, n))


def pool(memory):
    """Devices that have connected out to a meeting point, by name, each with that much memory."""
    point = MeetingPoint(SECRET)
    devices = {name: DeviceAgent(name, FakeEngine(), room) for name, room in memory.items()}
    servers = [AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address) for agent in devices.values()]
    return point, devices, servers, {name: point.agent(name, wait=5) for name in memory}


def test_devices_that_came_are_surveyed_the_model_is_placed_and_requests_are_answered():
    point, devices, servers, agents = pool({"a": 1000, "b": 1000})
    try:
        made, queue = bring_up(agents, "m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when="now",
                               context_tokens=8, peers=False)
        # They are not taken to reach each other: the model is whole on one, and the other helps.
        assert len(made.serving.plan.chosen.stages) == 1 and len(made.serving.helpers) == 1
        assert any("laid on one device whole" in line for line in made.rests_on)
        assert [token for token, _ in queue.submit("job", PROMPT, 8)] == alone()
        assert all(agent.table for agent in devices.values())  # each device was given its rows over its own connection
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_model_asked_for_in_another_precision_is_timed_and_held_under_it_on_every_device():
    point, devices, servers, agents = pool({"a": 1000, "b": 1000})
    try:
        made, queue = bring_up(agents, "m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when="now",
                               context_tokens=8, peers=False, compute_dtype="float32")
        held = {ref for agent in devices.values() for ref in agent._loaded}
        assert held and all(ref.compute_dtype == "float32" for ref in held)
        assert [token for token, _ in queue.submit("job", PROMPT, 8)] == alone()
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_precision_is_given_only_to_a_model_served_here_and_only_one_the_engines_compute_in():
    from fjotur.front import dtypes_of

    assert dtypes_of(["m", "n"], ["m=float32"]) == {"m": "float32", "n": ""}
    for wrong in ("x=float32", "m=float64", "m"):
        with pytest.raises(ValueError):
            dtypes_of(["m"], [wrong])


def test_devices_that_cannot_reach_each_other_are_not_given_a_model_none_of_them_holds():
    point, devices, servers, agents = pool({"a": 200, "b": 200})  # the model and what a job remembers take about 300; half of it about 150
    try:
        with pytest.raises(NoPlacement):
            bring_up(agents, "m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when="now",
                     probe=2, context_tokens=8, peers=False)
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_model_none_of_them_holds_is_cut_between_devices_that_reach_each_other_through_the_meeting_point():
    point, devices, servers, agents = pool({"a": 200, "b": 200})  # the model and what a job remembers take about 300; half of it about 150
    try:
        made, queue = bring_up(agents, "m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when="now",
                               probe=2, context_tokens=8, peers=True)
        assert len(made.serving.plan.chosen.stages) == 2 and not made.serving.helpers
        assert [token for token, _ in queue.submit("job", PROMPT, 8)] == alone()
        assert all(agent.settled for agent in devices.values())  # both took part
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_device_that_has_gone_is_found_out_in_seconds_not_waited_for():
    import time

    from fjotur.transport import TransportError

    point, devices, servers, agents = pool({"a": 1000, "b": 1000})
    try:
        made, queue = bring_up(agents, "m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when="now",
                               context_tokens=8, peers=False)
        home = made.serving.plan.chosen.stages[0].device
        assert point.came(home, 1) or agents[home]._idle  # it is here
        servers["ab".index(home)].close()  # the device holding the model goes away
        time.sleep(0.2)
        began = time.monotonic()
        with pytest.raises(TransportError):
            list(queue.submit("after", PROMPT, 8))
        assert time.monotonic() - began < 15
        assert not point.came("nobody", 0.2)
    finally:
        for server in servers:
            server.close()
        point.close()


def test_when_a_device_goes_the_model_is_laid_out_over_the_others_and_when_it_comes_back_over_all_again():
    import time

    from fjotur.front import Pool
    from fjotur.jobs import LineLost

    point = MeetingPoint(SECRET)
    servers = {name: AgentServer(DeviceAgent(name, FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
               for name in "ab"}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 1) else None

    try:
        with pytest.raises(LineLost, match="no device has come"):
            pool.submit("early", PROMPT, 8)
        assert all(point.came(name, ARRIVAL) for name in "ab")  # each comes on its own threads, in seconds on a busy machine
        assert [line.split()[0] for line in pool.look(present, "ab")] == ["CAME", "CAME", "PLACED"]
        home = pool.made.serving.plan.chosen.stages[0].device
        other = "b" if home == "a" else "a"
        assert [token for token, _ in pool.submit("one", PROMPT, 8)] == alone()
        assert pool.look(present, "ab") == []  # nothing changed: nothing is laid out again

        servers[home].close()  # the device that holds the model goes away
        time.sleep(0.2)
        happened = pool.look(present, "ab")
        assert happened[0].startswith(f"LEFT {home}") and happened[-1].startswith(f"PLACED 4 layers on {other}")
        assert pool.devices() == [other]
        assert [token for token, _ in pool.submit("two", PROMPT, 8)] == alone()  # the one that is left answers

        servers[home] = AgentServer(DeviceAgent(home, FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
        assert point.came(home, ARRIVAL)  # a name just gone is given again only after a while
        happened = pool.look(present, "ab")
        assert happened[0] == f"CAME {home}" and happened[-1].startswith("PLACED") and pool.devices() == ["a", "b"]
        assert [token for token, _ in pool.submit("three", PROMPT, 8)] == alone()

        for server in servers.values():
            server.close()  # everyone goes
        time.sleep(0.2)
        happened = pool.look(present, "ab")
        assert happened[-1].startswith("CANNOT SERVE") and pool.devices() == []
        with pytest.raises(LineLost, match="no layout of m stands"):
            pool.submit("four", PROMPT, 8)
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_a_device_that_holds_only_the_guesser_is_taken_in_and_writes_ahead():
    from fjotur.dispatch import GuessAheadForBatch
    from fjotur.front import Pool, said

    point = MeetingPoint(SECRET)
    allowed = {"big": {"m"}, "phone": {"small"}, "neither": {"other"}}  # the phone will not load the model itself
    servers = {name: AgentServer(DeviceAgent(name, FakeEngine(), 1000), SECRET, allowed_weights=allowed[name], join=point.address)
               for name in allowed}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                guesser=("small", 2))

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 1) else None

    try:
        assert all(point.came(name, ARRIVAL) for name in ["big", "phone", "neither"])  # each comes on its own threads, in seconds on a busy machine
        happened = pool.look(present, ["big", "phone", "neither"])
        assert any(line.startswith("  - phone holds the guesser only: weights not allowed") for line in happened)
        assert any(line.startswith("COULD NOT TAKE neither: weights not allowed on this device: m") for line in happened)
        assert pool.devices() == ["big", "phone"] and list(pool.only_guesser) == ["phone"]
        assert [stage.device for stage in pool.made.serving.plan.chosen.stages] == ["big"]
        assert pool.made.serving.guesser[0] == "phone" and pool.made.serving.guesser_apart
        assert "phone" not in pool.made.serving.helpers  # it holds no copy of the model, so it helps with nothing else
        assert isinstance(pool.made.rule, GuessAheadForBatch) and "small guesses on phone, never waited for" in said(pool.made)
        assert [token for token, _ in pool.submit("fast", PROMPT, 12, kind="batch")] == alone(12)
        assert [slot.name for slot in servers["phone"]._agent.table] == ["small (guesses)"]
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_without_a_guesser_a_device_that_will_not_hold_the_model_is_not_taken():
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    servers = {"big": AgentServer(DeviceAgent("big", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address),
               "phone": AgentServer(DeviceAgent("phone", FakeEngine(), 1000), SECRET, allowed_weights={"small"}, join=point.address)}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)
    try:
        assert all(point.came(name, ARRIVAL) for name in ["big", "phone"])  # each comes on its own threads, in seconds on a busy machine
        happened = pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 1) else None, ["big", "phone"])
        assert any(line.startswith("COULD NOT TAKE phone") for line in happened) and pool.devices() == ["big"]
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_a_guesser_is_placed_measured_once_and_laid_out_again_as_devices_go_and_come():
    import time

    from fjotur.dispatch import GuessAheadForBatch
    from fjotur.front import Pool, said

    point = MeetingPoint(SECRET)
    allowed = {"a": {"m", "small"}, "b": {"m", "small"}, "c": {"m"}}  # c will not load the guesser
    servers = {name: AgentServer(DeviceAgent(name, FakeEngine(), 1000), SECRET, allowed_weights=allowed[name], join=point.address)
               for name in "abc"}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                guesser=("small", 2))

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 1) else None

    try:
        assert all(point.came(name, ARRIVAL) for name in "abc")  # each comes on its own threads, in seconds on a busy machine
        happened = pool.look(present, "abc")
        assert [line.split()[0] for line in happened if not line.startswith("  -")] == ["CAME", "CAME", "CAME", "PLACED"]
        assert list(pool.without_guesser) == ["c"] and any("c will not hold the guesser" in line for line in happened)
        home = pool.made.serving.plan.chosen.stages[0].device
        where, small = pool.made.serving.guesser
        assert where in "ab" and where != home and pool.made.serving.guesser_apart and small.weights == "small"
        assert isinstance(pool.made.rule, GuessAheadForBatch) and "small guesses on " + where + ", never waited for" in said(pool.made)
        assert [token for token, _ in pool.submit("fast", PROMPT, 12, kind="batch")] == alone(12)
        assert len(pool._passes) == 1

        servers[where].close()  # the device that guesses goes away
        time.sleep(0.2)
        happened = pool.look(present, "abc")
        assert happened[0].startswith(f"LEFT {where}") and happened[-1].startswith("PLACED")
        assert [token for token, _ in pool.submit("still", PROMPT, 12, kind="batch")] == alone(12)
        measured = dict(pool._passes)

        servers[where] = AgentServer(DeviceAgent(where, FakeEngine(), 1000), SECRET, allowed_weights=allowed[where], join=point.address)
        assert point.came(where, ARRIVAL)  # a name just gone is given again only after a while
        happened = pool.look(present, "abc")
        assert happened[0] == f"CAME {where}" and pool.made.serving.guesser is not None
        if pool.made.serving.guesser[0] == where and pool.made.serving.plan.chosen.stages[0].device == home:
            assert pool._passes == measured  # the same layout as at first: not measured again
        assert [token for token, _ in pool.submit("again", PROMPT, 12, kind="batch")] == alone(12)
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_whoever_comes_is_taken_and_a_device_replaced_under_its_name_is_surveyed_anew(monkeypatch):
    import time
    from itertools import count

    from fjotur import transport
    from fjotur.front import Pool

    monkeypatch.setattr(transport, "STILL_HERE", 0.2)
    monkeypatch.setattr(transport, "REFUSED_AGAIN", 0.1)
    point = MeetingPoint(SECRET, reserved={"front"})
    ticks = count()
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: f"t{next(ticks)}", context_tokens=8)

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 0) else None

    def look():
        return pool.look(present, [*sorted(point.waiting()), *pool.devices()], point.id_of)

    servers = {}
    try:
        assert look() == [] and pool.queue is None  # nobody there yet
        servers["x"] = AgentServer(DeviceAgent("x", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
        assert point.came("x", 5)
        assert [line.split()[0] for line in look()] == ["CAME", "PLACED"]  # it was never named anywhere
        assert [token for token, _ in pool.submit("one", PROMPT, 8)] == alone()
        def measured():
            return next(source.when for (device, _), (_, source) in pool._cap.timings.items() if device == "x")

        standing, measured_at = pool.queue, measured()
        assert look() == [] and pool.queue is standing

        # A device that will not load this model: said once, and left alone after that.
        servers["no"] = AgentServer(DeviceAgent("no", FakeEngine(), 1000), SECRET, allowed_weights={"other"}, join=point.address)
        assert point.came("no", 5)
        happened = look()
        assert len(happened) == 1 and happened[0].startswith("COULD NOT TAKE no")
        assert look() == [] and pool.queue is standing  # the queue that stood was not replaced over it

        # The same name, another process: taken for a new device, and measured again.
        servers["x"].close()
        servers["x"] = AgentServer(DeviceAgent("x", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
        deadline = time.monotonic() + 5
        while point.id_of("x") != servers["x"].instance and time.monotonic() < deadline:
            time.sleep(0.05)
        assert point.id_of("x") == servers["x"].instance
        happened = look()
        # Finding the old one gone can use up the connection the new one had waiting; it is then taken at the next
        # look at which it has one again (on a busy machine that is not at once).
        deadline = time.monotonic() + 5
        while not any(line.startswith("PLACED") for line in happened) and time.monotonic() < deadline:
            time.sleep(0.05)
            happened += look()
        assert [line.split()[0] for line in happened] == ["LEFT", "CANNOT", "CAME", "PLACED"]
        assert measured() != measured_at
        assert [token for token, _ in pool.submit("two", PROMPT, 8)] == alone()
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_a_newcomer_the_layout_does_not_use_leaves_the_standing_queue_and_what_it_remembers():
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    servers = {"a": AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)}
    # They are not taken to reach each other, so a device that cannot hold the whole model has no part in the layout.
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, probe=2, keep=2)

    def look():
        return pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 1) else None, [*sorted(point.waiting()), *pool.devices()], point.id_of)

    try:
        assert point.came("a", 5) and [line.split()[0] for line in look()] == ["CAME", "PLACED"]
        standing = pool.queue
        first = [token for token, _ in pool.submit("one", PROMPT, 6)]
        servers["small"] = AgentServer(DeviceAgent("small", FakeEngine(), 200), SECRET, allowed_weights={"m"}, join=point.address)
        assert point.came("small", 5)
        happened = look()
        assert [line.split()[0] for line in happened] == ["CAME", "PLACED"] and "small" not in happened[-1]
        assert pool.queue is standing and pool.devices() == ["a", "small"]
        # The conversation answered before the newcomer came is still remembered: the next turn does not read it again.
        engine = pool._agents["a"]
        again = [token for token, _ in pool.submit("two", [*PROMPT, *first, 9], 4)]
        assert again and pool.queue is standing
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_the_layout_holds_memory_for_the_conversations_the_main_line_keeps(monkeypatch):
    import fjotur.front as front
    from fjotur.front import Pool

    asked = []

    def plan_from(*args, **options):
        asked.append(options.get("kept"))
        return real(*args, **options)

    real = front.plan_from
    monkeypatch.setattr(front, "plan_from", plan_from)
    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, probe=2, keep=2)
    try:
        assert point.came("a", 5)
        happened = pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 1) else None, sorted(point.waiting()), point.id_of)
        assert [line.split()[0] for line in happened] == ["CAME", "PLACED"]
        assert asked and set(asked) == {2}  # a model whose jobs can be taken back part of the way: the kept answers alone
    finally:
        server.close()
        point.close()


def test_the_tokens_a_pool_counts_written_leave_out_the_one_an_answer_ends_on():
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, probe=2)
    try:
        assert point.came("a", 5)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 1) else None, sorted(point.waiting()), point.id_of)
        written = [token for token, _ in pool.submit("one", PROMPT, 4)]
        ended = [token for token, _ in pool.submit("two", PROMPT, 4, stop={written[1]})]
        assert ended == written[:2]  # it ends on the second token
        assert pool.served["tokens"] == len(written) + 1
    finally:
        server.close()
        point.close()


# -- a job whose line is lost goes on over the next layout

import time as _time  # noqa: E402

from fjotur.contract import Sampling  # noqa: E402
from fjotur.jobs import LineLost, NoRoomHere  # noqa: E402


class Slow(FakeEngine):
    """Takes a moment over every pass, so that a test can take a device away in the middle of an answer."""

    def run(self, *args, **kwargs):
        _time.sleep(0.03)
        return super().run(*args, **kwargs)


def expected(n, sampling=Sampling(), prompt=PROMPT):
    reference = DeviceAgent("ref", FakeEngine(), 1000)
    reference.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    return list(generate([(reference, WHOLE)], "r", prompt, n, sampling))


class Devices:
    """A meeting point, devices that came to it, and a pool that looks when asked."""

    def __init__(self, rooms, engine=Slow, **options):
        from fjotur.front import Pool

        self.point = MeetingPoint(SECRET)
        self.engines = {name: engine() for name in rooms}
        self.agents = {name: DeviceAgent(name, self.engines[name], room) for name, room in rooms.items()}
        self.servers = {name: AgentServer(agent, SECRET, allowed_weights={"m"}, join=self.point.address) for name, agent in self.agents.items()}
        self.pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now",
                         **{"context_tokens": 8, **options})
        self.pool.on_loss = lambda: self.look(take_new=False)
        self.carried = []
        self.pool.on_carried = lambda *told: self.carried.append(told)
        for name in rooms:
            assert self.point.came(name, 5)
        self.look()

    def look(self, take_new=True):
        return self.pool.look(lambda name: self.point.agent(name, wait=2) if self.point.came(name, 0.5) else None,
                              [*sorted(self.point.waiting()), *self.pool.devices()], self.point.id_of, self.point.here, take_new)

    def home(self):
        return self.pool.made.serving.plan.chosen.stages[0].device

    def close(self):
        for server in self.servers.values():
            server.close()
        self.point.close()


@pytest.mark.parametrize("sampling", [Sampling(), Sampling(0.9, seed=11)])
def test_a_job_whose_device_goes_away_is_carried_on_by_the_next_layout_and_reads_the_same(sampling):
    there = Devices({"a": 1000, "b": 1000})
    try:
        answer, got = there.pool.submit("job", PROMPT, 12, sampling), []
        for token, _ in answer:
            got.append(token)
            if len(got) == 3:
                there.servers[there.home()].close()  # the device that is writing it
        assert got == expected(12, sampling) and answer.carries == 1
        assert len(there.carried) == 1 and there.carried[0][:2] == ("job", 1)  # it is said, so that it can be told apart later
        served = answer.served_by  # who wrote it: the layout it ended on, every layer once, counted from 1
        assert served["carries"] == 1 and [s["device"] for s in served["layers"]] == [there.home()]
        assert (served["layers"][0]["first"], served["layers"][-1]["last"]) == (1, 4)
        assert {s["computed_as"] for s in served["layers"]} == {FakeEngine().numerics(WHOLE)[1]}
        assert [token for token, _ in there.pool.submit("after", PROMPT, 6)] == expected(6)
    finally:
        there.close()


def test_a_job_is_carried_twice_and_two_jobs_are_carried_at_once():
    there = Devices({"a": 1000, "b": 1000, "c": 1000}, main_seats=2)
    try:
        one, two = there.pool.submit("one", PROMPT, 14), there.pool.submit("two", [9, 8], 14)
        got = [next(one)[0] for _ in range(3)]
        there.servers[there.home()].close()
        got += [next(one)[0] for _ in range(4)]
        there.servers[there.home()].close()  # and the one that took it on
        got += [token for token, _ in one]
        assert got == expected(14) and one.carries == 2
        assert [token for token, _ in two] == expected(14, prompt=[9, 8]) and two.carries >= 1
    finally:
        there.close()


def test_with_nobody_left_the_job_fails_after_the_wait_and_nothing_was_given_twice():
    there = Devices({"a": 1000}, carry_wait=0.6)
    try:
        answer, got, began = there.pool.submit("job", PROMPT, 12), [], _time.monotonic()
        with pytest.raises(LineLost, match="no layout took this job on within"):
            for token, _ in answer:
                got.append(token)
                if len(got) == 3:
                    there.servers["a"].close()
                    began = _time.monotonic()
        assert got == expected(12)[:len(got)] and 3 <= len(got) < 12 and 0.5 < _time.monotonic() - began < 5
    finally:
        there.close()


def test_a_job_its_device_has_no_room_for_waits_a_moment_and_goes_on_without_counting_a_lost_line():
    from fjotur.engine import NoRoom

    refused = []

    class Full(Slow):  # no room for the job once, a few tokens in (another job held the memory)
        def run(self, ref, job, **kwargs):
            if job == "full" and len(self.history.get((ref, job), ())) > 4 and not refused:
                refused.append(job)
                raise NoRoom("no memory of its own left for this job to remember 64 positions")
            return super().run(ref, job, **kwargs)

    there = Devices({"a": 1000}, engine=Full)
    try:
        answer = there.pool.submit("full", PROMPT, 12)
        assert [token for token, _ in answer] == expected(12)
        assert refused and answer.room_waits == 1 and answer.carries == 0 and there.carried == []
    finally:
        there.close()


def test_a_job_that_never_finds_room_fails_and_what_it_remembered_is_given_back():
    from fjotur.engine import NoRoom

    dropped = []

    class AlwaysFull(Slow):
        def run(self, ref, job, **kwargs):
            if job.startswith("full") and len(self.history.get((ref, job), ())) > 4:
                raise NoRoom("no memory of its own left for this job")
            return super().run(ref, job, **kwargs)

        def drop(self, ref, job):
            dropped.append(job)
            return super().drop(ref, job)

    there = Devices({"a": 1000}, engine=AlwaysFull, carry_wait=1.5)
    try:
        answer = there.pool.submit("full", PROMPT, 12)
        with pytest.raises(NoRoomHere, match="no device had room"):
            list(answer)
        last = answer._name  # the name it was last put in under: the one a device still holds
        deadline = _time.monotonic() + 5
        while last not in dropped and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert last in dropped  # the card does not keep a refused job's memory
    finally:
        there.close()


def test_a_prompt_read_over_again_and_refused_again_counts_as_waiting_so_a_job_that_never_fits_is_not_read_for_an_hour():
    from fjotur.engine import NoRoom

    refused = []

    class NeverFits(Slow):  # the prompt takes a while to read, and at its end the device has no room for the job: every time
        def run(self, ref, job, **kwargs):
            if job.startswith("long") and len(kwargs.get("tokens") or ()) > 4:
                _time.sleep(0.6)
                refused.append(job)
                raise NoRoom("no memory of its own left for a job to remember 4096 positions")
            return super().run(ref, job, **kwargs)

    there = Devices({"a": 1000}, engine=NeverFits, carry_wait=1.5)
    try:
        answer = there.pool.submit("long", [5, 6, 7, 8, 9, 10], 12)
        with pytest.raises(NoRoomHere, match="no device had room.*remember 4096 positions") as refused_here:
            list(answer)
        assert refused_here.value.positions == 4096 and refused_here.value.read is None
        # Put in again a second after the first refusal, it read the prompt again (0.6 s) and was refused again with
        # nothing written: 1.6 s of the 1.5 it may wait. Counting only the second between, it was read a third time.
        assert len(refused) == 2 and answer.room_waits == 1
    finally:
        there.close()


OUTGROWN = ("the card has no memory of its own left for a job to remember 4096 positions: it would remember 80.0 MiB, "
            "where 60.0 MiB is free (it stands at 2048 tokens read)")


@pytest.mark.parametrize("beside", ["nothing", "another model's job"])
def test_a_job_refused_for_its_own_memory_with_nothing_else_on_its_devices_is_told_at_once_and_is_not_read_again(beside):
    """A job its device has no room for is put in again after a moment: another job may have ended meanwhile. A
    job refused because what it remembers cannot grow, part way through its prompt, with no other job on its line
    and no beginning kept there, has nothing to wait for: put in again it reads all it had read over again and is
    refused at the same place. (A prompt of 128K tokens on a card with room for 65,536 positions was read twice,
    nine minutes each time, before its caller was told.) It is told at once, with where it stood. Not so while
    another model laid out over the same devices has a job there: that one may end, so this one waits as before."""
    from fjotur.engine import NoRoom

    refused = []

    class Outgrown(Slow):  # the prompt takes a while to read, and the job cannot grow past what it had read: every time
        def run(self, ref, job, **kwargs):
            if job.startswith("long") and len(kwargs.get("tokens") or ()) > 4:
                _time.sleep(0.6)
                refused.append(job)
                raise NoRoom(f"{job}: {OUTGROWN}")
            return super().run(ref, job, **kwargs)

    there = Devices({"a": 1000}, engine=Outgrown, carry_wait=4.0)
    if beside != "nothing":
        there.pool.others_work = lambda: True
    try:
        began, answer = _time.monotonic(), there.pool.submit("long", [5, 6, 7, 8, 9, 10], 12)
        with pytest.raises(NoRoomHere, match="remember 4096 positions") as refused_here:
            list(answer)
        assert (refused_here.value.positions, refused_here.value.read) == (4096, 2048)
        if beside == "nothing":
            assert refused == ["long"] and answer.room_waits == 0 and _time.monotonic() - began < 3
            assert "nothing else is on its devices" in str(refused_here.value)
        else:
            assert len(refused) > 1 and answer.room_waits >= 1 and "within 4 s" in str(refused_here.value)
    finally:
        there.close()


def test_a_job_refused_for_its_own_memory_while_another_job_is_in_its_line_is_put_in_again_as_before():
    """With another job in the line (here one that came while this one was being read, and waits for the seat),
    what is on the devices will have changed by the time this one is put in again: it waits a moment and is put in
    again, as before, and here it then has room."""
    import threading

    from fjotur.engine import NoRoom

    refused, reading = [], threading.Event()

    class OutgrownOnce(Slow):
        def run(self, ref, job, **kwargs):
            if job.startswith("long") and len(kwargs.get("tokens") or ()) > 4 and not refused:
                refused.append(job)
                reading.set()
                _time.sleep(0.5)  # (while it is read, the other job comes)
                raise NoRoom(f"{job}: {OUTGROWN}")
            return super().run(ref, job, **kwargs)

    there = Devices({"a": 1000}, engine=OutgrownOnce)
    try:
        answer, written = there.pool.submit("long", [5, 6, 7, 8, 9, 10], 12), []
        long = threading.Thread(target=lambda: written.extend(token for token, _ in answer), daemon=True)
        long.start()
        assert reading.wait(5)
        assert [token for token, _ in there.pool.submit("other", PROMPT, 12)] == expected(12)
        long.join(20)
        assert written == expected(12, prompt=[5, 6, 7, 8, 9, 10]) and refused == ["long"] and answer.room_waits == 1
    finally:
        there.close()


def test_with_every_device_of_the_model_gone_an_answer_ends_soon_and_says_who_holds_them():
    from fjotur.front import Interrupted

    there = Devices({"a": 1000}, carry_wait=30.0, alone_wait=0.5)
    there.pool.held_machines = lambda: {"mini": "the owner paused it"}
    try:
        answer, got, began = there.pool.submit("job", PROMPT, 12), [], _time.monotonic()
        with pytest.raises(Interrupted) as raised:
            for token, _ in answer:
                got.append(token)
                if len(got) == 3:
                    there.servers["a"].close()
                    began = _time.monotonic()
        assert raised.value.held == {"mini": "the owner paused it"} and "mini: the owner paused it" in str(raised.value)
        assert got == expected(12)[:len(got)] and _time.monotonic() - began < 10
    finally:
        there.close()


def test_closing_a_job_that_waits_for_a_layout_ends_it_and_puts_it_nowhere():
    import threading

    there = Devices({"a": 1000}, carry_wait=30.0)
    try:
        answer, got = there.pool.submit("job", PROMPT, 12), []
        threading.Timer(0.8, answer.close).start()
        began = _time.monotonic()
        for token, _ in answer:
            got.append(token)
            if len(got) == 3:
                there.servers["a"].close()
        assert len(got) < 12 and _time.monotonic() - began < 5 and answer.carries == 0
    finally:
        there.close()


def lay_out_over(there, *names):
    """Lay the model out over these devices only; the others stay here, and hold nothing of it any more."""
    there.pool.leaving = frozenset(set(there.agents) - set(names))
    there.pool.lay_out()
    for name in there.pool.leaving:
        there.agents[name].assign(())
    assert {stage.device for stage in there.pool.made.serving.plan.chosen.stages} == set(names) <= set(there.pool.devices())


@pytest.mark.parametrize("sampling", [Sampling(), Sampling(0.9, seed=11)])
@pytest.mark.parametrize("layouts", [("c", "ab"), ("ab", "c"), ("ab", "de", "ab")])
def test_jobs_go_on_over_the_layout_that_replaced_theirs_while_every_device_is_still_here(sampling, layouts):
    """A computer that comes can have the model cut anew: the device that wrote lets go of what it wrote with. The job
    being written and those that wait for its seat all go on over the new layout, once or twice, and read the same.
    (One written on a single device is one piece of work there, which goes on to its end on what it began with.)"""
    there = Devices({"a": 200, "b": 200, "c": 1000, "d": 200, "e": 200}, main_seats=1, peers=True)
    moves = len(layouts) - 1 if len(layouts[0]) > 1 else 0
    try:
        lay_out_over(there, *layouts[0])
        most = [40, 8, 8]  # the first is being written, long enough to be so at every change; the others wait for its seat
        answers = [there.pool.submit(f"job{i}", PROMPT, n, sampling) for i, n in enumerate(most)]
        got = [[] for _ in most]
        for times, names in enumerate(layouts[1:], 1):
            got[0].append(next(answers[0])[0])
            lay_out_over(there, *names)
            while answers[0].carries < min(times, moves):  # (what was written before the change is given out first)
                got[0].append(next(answers[0])[0])
        for tokens, answer in zip(got, answers):
            tokens += [token for token, _ in answer]
        assert got == [expected(n, sampling) for n in most]
        assert answers[0].carries == moves and all(answer.carries >= 1 for answer in answers[1:])
        until = _time.monotonic() + 10
        while not there.pool.queue.idle() and _time.monotonic() < until:
            _time.sleep(0.02)
        assert there.pool.queue.idle()  # every seat of the line that stands was given back
    finally:
        there.close()


def test_a_layout_with_fewer_seats_than_are_written_waits_and_what_stands_goes_on_answering():
    """Three answers are being written where the new layout has one seat: the device would refuse it, and every question
    asked meanwhile was refused too. The line that stands goes on, for new questions as well, and the new layout is made
    once there is room for what is written."""
    there = Devices({"a": 1000}, main_seats=3)
    try:
        pool = there.pool
        stood = pool.made
        answers = [pool.submit(f"job{i}", PROMPT, 40) for i in range(3)]
        firsts = [next(answer)[0] for answer in answers]
        pool.asked_seats = 1
        assert pool.lay_out() is stood and "3 answers are being written with a, which would have 1 seats" in pool.put_off
        assert there.look() == []  # still so, and said once
        after = pool.submit("after", PROMPT, 6)
        assert [token for token, _ in after] == expected(6)
        assert [[first, *(token for token, _ in answer)] for first, answer in zip(firsts, answers)] == [expected(40)] * 3
        assert not there.carried
        until = _time.monotonic() + 10
        while pool.put_off and _time.monotonic() < until:
            happened = there.look()
        assert not pool.put_off and [line.split()[0] for line in happened] == ["PLACED"] and pool.made.serving.main_seats == 1
        assert [token for token, _ in pool.submit("last", PROMPT, 6)] == expected(6)
    finally:
        there.close()


def test_a_line_that_is_never_idle_gets_its_new_layout_and_one_whose_device_goes_gets_it_at_once():
    from fjotur.front import PUT_OFF_S

    late = [0.0]
    there = Devices({"a": 1000, "b": 1000}, main_seats=3, clock=lambda: _time.monotonic() + late[0])
    try:
        pool, home = there.pool, there.home()
        lay_out_over(there, home)
        first = [pool.submit(f"first{i}", PROMPT, 40) for i in range(3)]
        for answer in first:
            next(answer)
        pool.asked_seats = 1
        pool.lay_out()
        assert pool.put_off
        late[0] = PUT_OFF_S + 1
        there.look()  # put off for long enough: what comes now waits, and is answered over the new layout
        after = [pool.submit(f"after{i}", PROMPT, 6) for i in range(3)]
        assert pool.put_off and pool.queue.in_work()[home] == 3 and len(pool.queue.waiting()) == 3
        for answer in first:
            list(answer)
        until = _time.monotonic() + 10
        while pool.put_off and _time.monotonic() < until:
            there.look()
        assert not pool.put_off and pool.made.serving.main_seats == 1
        assert [[token for token, _ in answer] for answer in after] == [expected(6)] * 3 and [a.carries for a in after] == [1] * 3
        # Put off again, and then the device that writes goes: over the other at once, whatever is being written.
        pool.asked_seats = 3
        pool.lay_out()
        more = [pool.submit(f"more{i}", PROMPT, 40) for i in range(3)]
        got = [[next(answer)[0]] for answer in more]
        pool.asked_seats = 1
        pool.lay_out()
        assert pool.put_off
        pool.leaving = frozenset()
        there.servers[home].close()
        there.look()
        assert not pool.put_off and there.home() != home
        for tokens, answer in zip(got, more):
            tokens += [token for token, _ in answer]
        assert got == [expected(40)] * 3
    finally:
        there.close()


def test_what_waits_in_a_line_held_for_a_new_layout_does_not_wait_for_good_where_none_can_be_made():
    from fjotur.assemble import NotAssembled
    from fjotur.front import PUT_OFF_S

    late = [0.0]
    there = Devices({"a": 1000, "b": 1000}, main_seats=3, clock=lambda: _time.monotonic() + late[0])
    try:
        pool, home = there.pool, there.home()
        lay_out_over(there, home)
        first = [pool.submit(f"first{i}", PROMPT, 40) for i in range(3)]
        for answer in first:
            next(answer)
        pool.asked_seats = 1
        pool.lay_out()
        late[0] = PUT_OFF_S + 1
        there.look()
        after = pool.submit("after", PROMPT, 6)
        stood, weigh = pool.queue, pool._weigh
        assert pool.put_off and stood.waiting() == ["after"]

        def cannot(*_, **__):
            raise NotAssembled("no room now")

        pool._weigh = cannot
        with pytest.raises(NotAssembled):
            pool.lay_out()
        assert pool.queue is None and stood.waiting() == []  # told that its line is lost, not left in one that starts nothing
        for answer in first:
            list(answer)
        pool._weigh = weigh
        pool.lay_out()
        assert [token for token, _ in after] == expected(6) and after.carries == 1
    finally:
        there.close()


class CallFrom:
    """A form that chooses nothing: a call stands open from its third token to its twelfth."""

    opens = checks = frozenset()
    pending = narrows = False
    reserve = 0

    def open_after(self, written):
        return 3 <= len(written) < 12

    def carried(self, written):
        pass

    def forced(self, written, left):
        return None

    instead = forced


def test_a_new_layout_waits_for_a_call_to_a_tool_that_is_being_written_and_not_for_ever():
    """A call cannot go on over another line: the answer failed where a computer came in the middle of one. The line
    that stands goes on until the call is whole, ten minutes at most; before the call and after it the answer goes on
    over the new layout, and where a device of its line goes, nothing is waited for."""
    from fjotur.front import CALLS_PUT_OFF_S

    def begun(pool, name, tokens):
        answer = pool.submit(name, PROMPT, 40, within=CallFrom())
        return answer, [next(answer)[0] for _ in range(tokens)]

    def over_c():
        assert not there.pool.put_off and {stage.device for stage in there.pool.made.serving.plan.chosen.stages} == {"c"}
        for name in "ab":  # what they held of the model is given up, as where several models share them
            there.agents[name].assign(())

    late = [0.0]
    there = Devices({"a": 200, "b": 200, "c": 1000}, main_seats=1, peers=True, clock=lambda: _time.monotonic() + late[0])
    try:
        pool = there.pool
        for tokens in (2, 5, 13):  # before the call, in it, after it
            lay_out_over(there, "a", "b")
            answer, got = begun(pool, f"job{tokens}", tokens)
            pool.leaving = frozenset()
            if tokens == 5:
                stood = pool.made
                assert pool.lay_out() is stood and pool.put_off == "a call to a tool is being written"
                while len(got) < 12:
                    got.append(next(answer)[0])
                pool.lay_out()  # the call is whole
            else:
                pool.lay_out()
            over_c()
            got += [token for token, _ in answer]
            assert got == expected(40) and answer.carries == 1
        lay_out_over(there, "a", "b")
        answer, _ = begun(pool, "long", 5)
        pool.leaving = frozenset()
        pool.lay_out()
        assert pool.put_off
        late[0] += CALLS_PUT_OFF_S + 1
        pool.lay_out()
        over_c()
        with pytest.raises(LineLost, match="a call to a tool was being written"):
            list(answer)
        lay_out_over(there, "a", "b")
        answer, _ = begun(pool, "lost", 5)
        pool.leaving = frozenset()
        pool.lay_out()
        assert pool.put_off
        there.servers["a"].close()
        there.look()
        over_c()
        with pytest.raises(LineLost, match="a call to a tool was being written"):
            list(answer)
    finally:
        there.close()


def test_a_long_question_being_read_as_its_layout_is_replaced_is_answered_over_the_new_one():
    from fjotur.jobs import Reading

    prompt = list(range(5, 45))
    there = Devices({"a": 200, "b": 200, "c": 1000}, main_seats=1, peers=True, read_in=2)
    try:
        lay_out_over(there, "c")
        answer, got = there.pool.submit("job", prompt, 6), []
        assert isinstance(next(answer), Reading)
        lay_out_over(there, "a", "b")
        got = [item[0] for item in answer if not isinstance(item, Reading)]
        assert got == expected(6, prompt=prompt) and answer.carries == 1
    finally:
        there.close()


def test_thinking_streamed_over_http_as_its_layout_is_replaced_reads_as_if_nothing_had_happened():
    import http.client
    import json

    from test_entry_http import KEY, USER, thought_and_answer

    from fjotur.entry import Entry, Model
    from fjotur.entry_http import EntryServer

    written, codec = thought_and_answer()
    there = Devices({"a": 400, "b": 400, "c": 1000}, main_seats=1, peers=True, context_tokens=20)
    entry = Entry({"m": Model(there.pool, codec, 20)}, iter(("before", "over")).__next__, _time.monotonic)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=9, new_seed=lambda: 1,
                         clock=lambda: 1_700_000_000.0)

    def asked(changes):
        link = http.client.HTTPConnection(*server.address, timeout=30)
        link.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0,
                                                                 "stream": True}), {"Authorization": "Bearer " + KEY.decode()})
        response, said = link.getresponse(), {"reasoning_content": "", "content": ""}
        assert response.status == 200, response.read()
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            assert "error" not in event, event
            for choice in event["choices"]:
                for what in said:
                    said[what] += choice["delta"].get(what) or ""
            if said["reasoning_content"] and changes:
                lay_out_over(there, *changes.pop())  # in the middle of its thinking
        link.close()
        return said

    try:
        lay_out_over(there, "a", "b")
        assert len(there.pool.made.serving.plan.chosen.stages) == 2
        whole = asked([])
        assert whole["reasoning_content"] and whole["content"] and not there.carried
        assert asked(["c"]) == whole and len(there.carried) == 1
    finally:
        server.close()
        there.close()


def test_a_layout_replaced_meanwhile_does_not_have_an_error_of_the_jobs_own_tried_for_ever():
    from fjotur.engine import EngineError

    class Breaks(Slow):
        def run(self, ref, job, **kwargs):
            if job.startswith("bad") and len(self.history.get((ref, job), ())) > 4:
                raise EngineError("this engine cannot go on with that job")
            return super().run(ref, job, **kwargs)

    there = Devices({"a": 200, "b": 200, "c": 1000}, engine=Breaks, main_seats=1, peers=True)
    try:
        lay_out_over(there, "c")
        answer = there.pool.submit("bad", PROMPT, 12)
        next(answer)
        lay_out_over(there, "a", "b")
        with pytest.raises(Exception, match="cannot go on with that job"):
            list(answer)
        assert answer.carries == 1  # put in once more where it might have been the layout's fault, and then told
    finally:
        there.close()


def test_an_error_that_is_the_jobs_own_is_not_carried():
    from fjotur.engine import EngineError

    class Breaks(Slow):
        def run(self, ref, job, **kwargs):
            if job == "bad" and len(self.history.get((ref, job), ())) > 4:
                raise EngineError("this engine cannot go on with that job")
            return super().run(ref, job, **kwargs)

    there = Devices({"a": 1000, "b": 1000}, engine=Breaks)
    try:
        answer = there.pool.submit("bad", PROMPT, 12)
        with pytest.raises(Exception) as raised:
            list(answer)
        assert not isinstance(raised.value, LineLost) and answer.carries == 0
        assert [token for token, _ in there.pool.submit("fine", PROMPT, 6)] == expected(6)  # the line still stands
    finally:
        there.close()


def test_a_line_that_may_not_follow_the_lost_one_does_not_carry_its_job():
    import threading

    class Other(Slow):
        def numerics(self, ref):
            return ("another engine", "exact")

    there = Devices({"a": 1000})
    try:
        answer, got = there.pool.submit("job", PROMPT, 12), []
        with pytest.raises(LineLost, match="may not carry on from it"):
            for token, _ in answer:
                got.append(token)
                if len(got) == 3:
                    there.servers["b"] = AgentServer(DeviceAgent("b", Other(), 1000), SECRET, allowed_weights={"m"}, join=there.point.address)
                    assert there.point.came("b", 5)
                    there.servers["a"].close()
                    threading.Timer(0.5, there.look).start()  # the round that takes newcomers in, as the watcher makes it
        assert len(got) < 12
    finally:
        there.close()


def test_what_a_surviving_device_remembered_of_a_carried_job_is_dropped():
    there = Devices({"a": 200, "b": 200, "c": 200}, peers=True, probe=2)  # the model is cut over two of them
    try:
        stages = [stage.device for stage in there.pool.made.serving.plan.chosen.stages]
        assert len(stages) == 2
        answer, got = there.pool.submit("job", PROMPT, 12), []
        for token, _ in answer:
            got.append(token)
            if len(got) == 3:
                there.servers[stages[0]].close()
        assert got == expected(12) and answer.carries == 1
        deadline = _time.monotonic() + 5
        def remembered():
            return {name: sorted(job for jobs in agent.live()["job_memory_bytes"].values() for job in jobs)
                    for name, agent in there.agents.items() if name != stages[0]}

        while any(remembered().values()) and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert not any(remembered().values()), remembered()
    finally:
        there.close()


@pytest.mark.parametrize("laid_out_in", [0.0, 0.4], ids=["at once", "after a while"])
def test_a_job_is_carried_when_a_later_device_of_its_line_goes_silent(laid_out_in):
    """And carried once: it learns that its line is lost before the layout to follow stands (the longer that takes
    to make, the surer), and is not put on the lost line again in between."""
    import threading

    class Gated(Slow):
        """Can be made to hold every pass until let go: a device that is there and does not get on with it."""

        def __init__(self):
            super().__init__()
            self.go = threading.Event()
            self.go.set()

        def run(self, *args, **kwargs):
            self.go.wait(20)
            return super().run(*args, **kwargs)

    there = Devices({"a": 200, "b": 200, "c": 200}, engine=Gated, peers=True, probe=2, carry_wait=15.0)  # cut over two of the three
    try:
        first, later = [stage.device for stage in there.pool.made.serving.plan.chosen.stages]
        silent = {later}
        lay_out = there.pool.lay_out
        there.pool.lay_out = lambda *args, **kwargs: (_time.sleep(laid_out_in), lay_out(*args, **kwargs))[1]
        there.pool.on_loss = lambda: there.pool.look(
            lambda name: None, there.pool.devices(), there.point.id_of, lambda name: name not in silent, take_new=False)
        answer, got = there.pool.submit("job", PROMPT, 12), []
        began = _time.monotonic()
        for token, _ in answer:
            got.append(token)
            if len(got) == 3:
                there.engines[later].go.clear()  # the later device stops in the middle of a pass; the first waits for it
                threading.Timer(0.3, there.pool.on_loss).start()  # and a look finds it gone
        # The job talks to the first device only, which is still there: it was told all the same, and went on elsewhere.
        assert got == expected(12) and answer.carries == 1
        assert _time.monotonic() - began < 10  # not the first device's patience with the later one (30 s)
        assert later not in [stage.device for stage in there.pool.made.serving.plan.chosen.stages]
    finally:
        for engine in there.engines.values():
            engine.go.set()
        there.close()


def test_a_device_back_under_its_name_as_another_engine_does_not_carry_its_old_jobs():
    import threading

    class Other(Slow):
        def numerics(self, ref):
            return ("another engine", "exact")

    there = Devices({"a": 1000}, carry_wait=10.0)
    try:
        answer, got = there.pool.submit("job", PROMPT, 12), []

        def come_back():  # the same name, another process, and it computes differently
            there.servers["a"] = AgentServer(DeviceAgent("a", Other(), 1000), SECRET, allowed_weights={"m"}, join=there.point.address)
            end = _time.monotonic() + ARRIVAL  # the name is this process's once the meeting point says so, not on a link of the last
            while there.point.id_of("a") != there.servers["a"].instance and _time.monotonic() < end:
                _time.sleep(0.05)
            there.look()

        with pytest.raises(LineLost, match="may not carry on from it"):
            for token, _ in answer:
                got.append(token)
                if len(got) == 3:
                    there.servers["a"].close()
                    threading.Timer(0.5, come_back).start()
        assert 3 <= len(got) < 12 and answer.carries == 0
    finally:
        there.close()


def test_a_job_closed_while_it_is_being_put_in_another_line_leaves_nothing_running():
    import threading

    there = Devices({"a": 1000, "b": 1000})
    try:
        answer, got = there.pool.submit("job", PROMPT, 40), []
        started = there.pool._start

        def and_close(*args, **kwargs):  # the reader goes away at the very moment the job is put in the next line
            made = started(*args, **kwargs)
            answer._closed = True
            return made

        for token, _ in answer:
            got.append(token)
            if len(got) == 3:
                there.pool._start = and_close
                there.servers[there.home()].close()
        assert len(got) < 40 and answer.carries == 0
        deadline = _time.monotonic() + 5
        def working():
            return [name for name, agent in there.agents.items() if name in there.pool.devices() and agent.live()["running"]]
        while working() and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert not working()
    finally:
        there.close()


# -- answers read again by another device

class Astray(Slow):
    """A device that does not compute what the others do."""

    def run(self, ref, job, **kwargs):
        from dataclasses import replace

        out = super().run(ref, job, **kwargs)
        return replace(out, tokens=tuple(token + 1 for token in out.tokens))


def settled(pool, total, within=10):
    deadline = _time.monotonic() + within
    while sum(pool.checked.values()) + sum(pool.unchecked.values()) < total and _time.monotonic() < deadline:
        _time.sleep(0.05)
    return dict(pool.checked), dict(pool.unchecked)


def test_an_answer_is_read_again_by_a_helper_which_agrees_and_remembers_nothing_of_it():
    there = Devices({"a": 1000, "b": 1000}, check_share=1.0, check_draw=lambda: 0.0)
    told = []
    there.pool.on_checked = lambda *what: told.append(what)
    try:
        helper = next(iter(there.pool.made.serving.helpers))
        assert [slot.name for slot in there.agents[helper].table] == ["m", "m (checks)"]  # a seat of its own for checking
        assert [token for token, _ in there.pool.submit("job", PROMPT, 12)] == expected(12)
        assert settled(there.pool, 1) == ({"agree": 1}, {})
        assert until(lambda: told)  # said on the checks' thread just after it is counted
        assert told[0][0] == "job" and told[0][1] == [there.home()] and told[0][2] == helper and told[0][3].positions == 12
        assert not any(there.agents[helper].live()["job_memory_bytes"].values())
        # Not every answer is drawn, and without a share none is and no seat is kept for it.
        there.pool._check_share, there.pool._check_draw = 0.5, lambda: 0.99  # half of them are drawn, and this one is not
        list(there.pool.submit("undrawn", PROMPT, 6))
        _time.sleep(0.3)
        assert sum(there.pool.checked.values()) == 1
    finally:
        there.close()
    plain = Devices({"a": 1000, "b": 1000})
    try:
        assert all([slot.name for slot in agent.table] == ["m"] for agent in plain.agents.values())
    finally:
        plain.close()


def test_a_device_that_computes_something_else_is_found_out_whichever_of_the_two_it_is():
    for astray in "ab":
        there = Devices({"a": 1000, "b": 1000}, check_share=1.0, check_draw=lambda: 0.0)
        told = []
        there.pool.on_checked = lambda *what: told.append(what)
        try:
            there.agents[astray].__dict__["_engine"].__class__ = Astray  # from now on this one is wrong
            list(there.pool.submit("job", PROMPT, 12))
            assert settled(there.pool, 1) == ({"disagree": 1}, {})
            assert until(lambda: told)  # said on the checks' thread just after it is counted
            job, writers, checker, found = told[0]
            assert {*writers, checker} == {"a", "b"} and len(found.differ) >= 3  # that they differ; not which one is wrong
        finally:
            there.close()


def test_what_cannot_be_checked_is_counted_with_the_reason():
    alone_there = Devices({"a": 1000}, check_share=1.0, check_draw=lambda: 0.0)
    try:
        list(alone_there.pool.submit("job", PROMPT, 6))
        assert settled(alone_there.pool, 1) == ({}, {"no other device holds the whole model": 1})
    finally:
        alone_there.close()
    there = Devices({"a": 1000, "b": 1000, "c": 1000}, check_share=1.0, check_draw=lambda: 0.0)
    try:
        answer, got = there.pool.submit("job", PROMPT, 12), []
        for token, _ in answer:
            got.append(token)
            if len(got) == 3:
                there.servers[there.home()].close()
        assert got == expected(12) and answer.carries == 1
        assert settled(there.pool, 1) == ({}, {"it changed lines while it was written": 1})
    finally:
        there.close()


def test_a_device_with_a_record_of_agreeing_is_checked_less_and_one_that_differs_is_checked_on_everything_again():
    from fjotur.checks import Earned

    rate, draws = Earned(floor=0.1, trust_after=2), iter([0.0, 0.0, 0.3, 0.0])
    there = Devices({"a": 1000, "b": 1000}, check_share=0.1, check_rate=rate, check_draw=lambda: next(draws))
    try:
        writer = there.home()
        for job in ("one", "two"):  # no record: drawn at 0.0, checked
            list(there.pool.submit(job, PROMPT, 6))
        assert settled(there.pool, 2) == ({"agree": 2}, {})
        assert until(lambda: rate.in_a_row(writer) == 2)  # the record is kept just after a check is counted
        assert rate.in_a_row(writer) == 2 and rate.share([writer]) == 0.5
        list(there.pool.submit("three", PROMPT, 6))  # drawn at 0.3, under the odds it has earned: still checked
        assert settled(there.pool, 3) == ({"agree": 3}, {})
        there.agents[writer].__dict__["_engine"].__class__ = Astray
        list(there.pool.submit("four", PROMPT, 12))
        assert settled(there.pool, 4) == ({"agree": 3, "disagree": 1}, {})
        assert until(lambda: rate.in_a_row(writer) == 0)
        assert rate.in_a_row(writer) == 0 and rate.share([writer]) == 1.0
    finally:
        there.close()


class Plodding(FakeEngine):
    """Takes a while over a long pass, as a check is, and next to none over a short one."""

    def run(self, ref, job, *, tokens=None, **kwargs):
        _time.sleep(0.02 * len(tokens or ()))
        return super().run(ref, job, tokens=tokens, **kwargs)


def test_a_check_under_way_neither_delays_nor_fails_the_jobs_that_come():
    there = Devices({"a": 1000, "b": 1000}, engine=Plodding, check_share=1.0, check_draw=lambda: 0.0)
    try:
        helper = next(iter(there.pool.made.serving.helpers))
        list(there.pool.submit("first", PROMPT, 40))  # its check now reads 43 tokens on the helper: most of a second
        deadline = _time.monotonic() + 5
        while not there.agents[helper].live()["running"] and _time.monotonic() < deadline:
            _time.sleep(0.005)
        assert there.agents[helper].live()["running"]  # the check is under way
        answers = [there.pool.submit(name, PROMPT, 12) for name in ("one", "two")]  # the second waits, and a copy of it goes to the helper
        assert all([token for token, _ in answer] == expected(12) for answer in answers)
        # The helper took the copy while it was checking: with the check in the helper's own seat it would have refused it.
        # Whether its copy then won is a race the machine's load decides, so only that it took one is asserted, and the
        # checks are counted by who wrote each answer.
        assert there.pool.queue.copies["started"] >= 1 and not answers[0].by_helper
        by_helper = sum(answer.by_helper for answer in answers)
        checked, unchecked = settled(there.pool, 3)
        assert checked == {"agree": 3 - by_helper}
        assert unchecked == ({"a helper wrote it, and the main line is not asked to check": by_helper} if by_helper else {})
        assert not there.pool.queue.cleanup_errors
    finally:
        there.close()


def test_the_model_is_laid_out_again_while_a_check_and_a_copy_are_both_under_way_on_the_helper():
    there = Devices({"a": 1000, "b": 1000, "c": 1000}, check_share=1.0, check_draw=lambda: 0.0)
    try:
        helpers = sorted(there.pool.made.serving.helpers)
        list(there.pool.submit("first", PROMPT, 40))  # its check is now under way on a helper
        answers = [there.pool.submit(name, PROMPT, 30) for name in ("one", "two")]  # and a copy of the one that waits
        next(answers[0])
        there.servers[helpers[-1]].close()  # one helper goes while all that is under way
        _time.sleep(0.2)
        happened = there.look()
        assert happened[0].startswith(f"LEFT {helpers[-1]}") and happened[-1].startswith("PLACED"), happened
        got = [[token for token, _ in answer] for answer in answers]
        assert len(got[0]) == 29 and got[1] == expected(30)
        assert [token for token, _ in there.pool.submit("after", PROMPT, 6)] == expected(6)
        left = sorted(there.pool.made.serving.helpers)[0]
        assert [slot.name for slot in there.agents[left].table][-1] == "m (checks)"
    finally:
        there.close()


def test_a_device_that_could_not_be_reached_when_it_came_is_tried_again_and_one_that_refused_is_not(monkeypatch):
    from fjotur import front
    from fjotur.transport import TransportError

    monkeypatch.setattr(front, "TRY_AGAIN", 0.3)
    there = Devices({"a": 1000})
    try:
        there.servers["b"] = AgentServer(DeviceAgent("b", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=there.point.address)
        there.servers["no"] = AgentServer(DeviceAgent("no", FakeEngine(), 1000), SECRET, allowed_weights={"other"}, join=there.point.address)
        assert there.point.came("b", 5) and there.point.came("no", 5)
        taking, calls = there.pool.add, []

        def unreachable_once(name, agent, instance=""):
            calls.append(name)
            if name == "b" and calls.count("b") == 1:
                raise TransportError("no usable answer from b: The read operation timed out")
            return taking(name, agent, instance)

        there.pool.add = unreachable_once
        first = there.look()
        assert sum(line.startswith("COULD NOT TAKE") for line in first) == 2
        assert there.look() == []  # neither is tried again at once
        _time.sleep(0.4)
        again = there.look()
        assert again[0] == "CAME b" and again[-1].startswith("PLACED") and not any("no" == line.split()[-1] for line in again)
        assert calls.count("no") == 1  # the one that would not load the model is left alone
    finally:
        there.close()


# -- with one device only, the guesser goes beside the main line if that was measured to pay

class Weighed(FakeEngine):
    """A pass of the model takes its time; a pass of the small one takes ``small`` seconds."""

    small = 0.001

    def run(self, ref, job, **kwargs):
        _time.sleep(type(self).small if ref.weights == "small" else 0.02)
        return super().run(ref, job, **kwargs)


def one_device_with(engine):
    point = MeetingPoint(SECRET)
    agent = DeviceAgent("a", engine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m", "small"}, join=point.address)
    from fjotur.front import Pool

    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, guesser=("small", 2))
    assert point.came("a", 5)
    happened = pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
    return point, agent, server, pool, happened


def test_alone_on_a_device_the_guesser_is_tried_beside_the_main_line_and_used_when_it_pays():
    from fjotur.dispatch import GuessForBatch
    from fjotur.front import said

    point, agent, server, pool, happened = one_device_with(Weighed)
    try:
        assert happened[-1].startswith("PLACED") and "small guesses on a, taking turns" in said(pool.made)
        assert isinstance(pool.made.rule, GuessForBatch) and pool.made.rule.guesses >= 2
        assert [slot.name for slot in agent.table] == ["m", "small (guesses)"]
        assert [token for token, _ in pool.submit("fast", PROMPT, 12, kind="batch")] == expected(12)
        assert [token for token, _ in pool.submit("plain", PROMPT, 6)] == expected(6)
        measured = dict(pool._cap.guesses)
        pool.lay_out()
        assert pool._cap.guesses == measured  # measured once
    finally:
        server.close()
        point.close()


def test_a_guesser_that_does_not_pay_beside_the_main_line_is_not_kept_there():
    class Heavy(Weighed):
        small = 0.05  # the small model is slower than the one it would guess for

    point, agent, server, pool, happened = one_device_with(Heavy)
    try:
        assert happened[-1].startswith("PLACED") and pool.made.serving.guesser is None and len(pool._no_gain) == 1
        assert [slot.name for slot in agent.table] == ["m"]  # the guesser is not left in memory for nothing
        assert [token for token, _ in pool.submit("job", PROMPT, 12, kind="batch")] == expected(12)
        pool.lay_out()
        assert len(pool._no_gain) == 1 and pool.made.serving.guesser is None  # and it is not tried again
    finally:
        server.close()
        point.close()


def test_measuring_for_a_guesser_waits_while_the_line_has_work_and_is_done_when_it_is_free():
    from fjotur.front import said

    point, agent, server, pool, happened = one_device_with(Weighed)

    def look():
        return pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)

    try:
        assert "taking turns" in said(pool.made)
        pool._cap.guesses.clear()  # as if it had not been measured yet
        answer = pool.submit("job", PROMPT, 30)
        got = [next(answer)[0] for _ in range(3)]
        made = pool.lay_out()  # the model is laid out again while that job is being written
        assert made.serving.guesser is None and pool._measure_later and not pool._cap.guesses  # not measured over the job
        got += [token for token, _ in answer]
        assert got == expected(30)  # and the job was not failed by a measurement taking its seat
        happened = look()  # nothing came or went, but the line is free now
        assert len(happened) == 1 and "small guesses on a, taking turns" in happened[0] and not pool._measure_later
        assert [token for token, _ in pool.submit("fast", PROMPT, 12, kind="batch")] == expected(12)
    finally:
        server.close()
        point.close()


def test_a_guessed_answer_whose_guessing_device_goes_away_is_still_finished():
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    agents = {name: DeviceAgent(name, Weighed(), 1000) for name in "ab"}
    servers = {name: AgentServer(agent, SECRET, allowed_weights={"m", "small"}, join=point.address) for name, agent in agents.items()}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, guesser=("small", 2))

    def look(take_new=True):
        return pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None,
                         [*sorted(point.waiting()), *pool.devices()], point.id_of, point.here, take_new)

    pool.on_loss = lambda: look(False)
    failed = []
    pool.on_failed = lambda job, error: failed.append((job, error))
    try:
        assert all(point.came(name, 5) for name in "ab")
        look()
        where = pool.made.serving.guesser[0]
        assert pool.made.serving.guesser_apart
        answer, got = pool.submit("job", PROMPT, 30, kind="batch"), []
        for token, _ in answer:
            got.append(token)
            if len(got) == 4:
                servers[where].close()  # the device that guesses goes, in the middle of a guessed answer
        assert got == expected(30) and not failed
        assert [token for token, _ in pool.submit("after", PROMPT, 12, kind="batch")] == expected(12)
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_a_helper_that_goes_while_the_line_is_busy_fails_no_job_and_the_queue_that_stood_goes_on():
    """Only a helper has gone: the main line's jobs are where they were, and so is the count of its seats. (A
    queue made anew over the same main line took its seat for free while a job still sat in it, and the device
    refused what it started.)"""
    there = Devices({"a": 1000, "b": 1000})
    try:
        helper = next(iter(there.pool.made.serving.helpers))
        stood = there.pool.queue
        answers = [there.pool.submit(f"job {n}", PROMPT, 20) for n in range(4)]  # one is being written; the others wait, one of them copied
        first = next(answers[0])
        there.servers[helper].close()
        _time.sleep(0.2)
        happened = there.look()
        assert happened[0].startswith(f"LEFT {helper}") and happened[-1].startswith("PLACED"), happened
        assert there.pool.queue is stood and not there.pool.made.serving.helpers
        later = [there.pool.submit(f"later {n}", PROMPT, 10) for n in range(3)]  # these come while the earlier ones are still being written
        assert [first[0], *(token for token, _ in answers[0])] == expected(20)
        assert all([token for token, _ in answer] == expected(20) for answer in answers[1:])
        assert all([token for token, _ in answer] == expected(10) for answer in later)
    finally:
        there.close()


def test_a_helper_that_comes_while_the_line_is_busy_joins_the_queue_that_stands():
    there = Devices({"a": 1000})
    try:
        stood = there.pool.queue
        answers = [there.pool.submit(f"job {n}", PROMPT, 20) for n in range(3)]
        first = next(answers[0])
        class Slower(Slow):  # so that the main line stays where it is: which of two alike is found faster varies from run to run
            def run(self, *args, **kwargs):
                _time.sleep(0.12)
                return super().run(*args, **kwargs)

        there.agents["b"] = DeviceAgent("b", Slower(), 1000)
        there.servers["b"] = AgentServer(there.agents["b"], SECRET, allowed_weights={"m"}, join=there.point.address)
        assert there.point.came("b", 5)
        happened = there.look()
        assert happened[-1].startswith("PLACED") and sorted(there.pool.made.serving.helpers) == ["b"], happened
        assert there.pool.queue is stood
        later = [there.pool.submit(f"later {n}", PROMPT, 10) for n in range(3)]
        assert [first[0], *(token for token, _ in answers[0])] == expected(20)
        assert all([token for token, _ in answer] == expected(20) for answer in answers[1:])
        assert all([token for token, _ in answer] == expected(10) for answer in later)
        assert stood.copies["started"] >= 1  # and the newcomer was put to use by the queue that was already there
    finally:
        there.close()


def test_jobs_share_the_passes_of_a_device_measured_to_gain_from_it_and_one_that_cannot_be_measured_serves_one_at_a_time():
    from fjotur.engine import EngineError
    from fjotur.front import Pool

    class CannotShare(FakeEngine):
        def generate(self, *args, **kwargs):  # its whole model will not write here: nothing to measure sharing on
            raise EngineError("cannot write")

    point = MeetingPoint(SECRET)
    servers = [AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address),
               AgentServer(DeviceAgent("b", CannotShare(), 1000), SECRET, allowed_weights={"m"}, join=point.address)]
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, batch=True)

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 1) else None

    try:
        assert all(point.came(name, ARRIVAL) for name in "ab")  # each comes on its own threads, in seconds on a busy machine
        happened = pool.look(present, "ab")
        assert sorted(line.split()[1] for line in happened if line.startswith("CAME")) == ["a", "b"]  # both taken in
        assert any(device == "a" and way for device, _, way in pool._cap.curves)  # measured on the device, doubled
        assert "b" in pool.sharing and "cannot write" in pool.sharing["b"]  # said, and served one job at a time
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_pool_says_what_it_measures_before_it_serves_and_nothing_once_it_does_or_turns_the_device_away():
    """The first start of a pool: while a device that came is measured (its layers, then jobs together), the pool says
    so, since when, at once; once it serves, nothing; and not left saying so when the device is turned away."""
    from fjotur.engine import EngineError
    from fjotur.front import Pool

    class Refusing(FakeEngine):
        def load(self, *args, **kwargs):
            raise EngineError("no room")

    point = MeetingPoint(SECRET)
    servers = [AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address)]
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, batch=True)
    said = []
    pool.on_measuring = lambda: said.append(None if pool.measuring is None else dict(pool.measuring))

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 1) else None

    try:
        assert point.came("a", ARRIVAL)  # each comes on its own threads, in seconds on a busy machine
        pool.look(present, "a")
        assert [step and step["step"] for step in said] == ["layers", "together", None]
        assert said[0]["since"] == said[1]["since"] and said[1]["eta_s"] is None
        assert pool.made is not None and pool.measuring is None
        said.clear()
        servers.append(AgentServer(DeviceAgent("b", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address))
        assert point.came("b", ARRIVAL)  # each comes on its own threads, in seconds on a busy machine
        pool.look(present, "ab")
        assert said == []  # measured beside the line that serves: the model is not "measuring"

        other = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)
        turned = []
        other.on_measuring = lambda: turned.append(other.measuring)
        servers.append(AgentServer(DeviceAgent("c", Refusing(), 1000), SECRET, allowed_weights={"m"}, join=point.address))
        assert point.came("c", ARRIVAL)  # each comes on its own threads, in seconds on a busy machine
        other.look(present, "c")
        assert other.measuring is None and turned and turned[-1] is None
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_helper_takes_several_batch_jobs_at_once_and_those_it_had_go_on_elsewhere_when_it_leaves():
    """Through the pool as it runs: the helper's seats are read off its own curve, it is given that many batch jobs
    to write by itself, and when it leaves halfway each of them is carried to the line that is left and reads the
    same as if nothing had happened."""
    from fjotur.front import Pool

    class Taking(FakeEngine):  # a moment over every pass: "a" is the main line, and "b" helps
        def __init__(self, seconds):
            super().__init__()
            self.seconds = seconds

        def run(self, *args, **kwargs):
            _time.sleep(self.seconds)
            return super().run(*args, **kwargs)

    point = MeetingPoint(SECRET)
    servers = {"a": AgentServer(DeviceAgent("a", Taking(0.002), 1000), SECRET, allowed_weights={"m"}, join=point.address),
               "b": AgentServer(DeviceAgent("b", Taking(0.006), 1000), SECRET, allowed_weights={"m"}, join=point.address)}
    from fjotur.place import WithinBudget

    # Seats read by a budget no measurement comes near: as many as were measured and fit, however noisy the timing on
    # a busy machine (by a share of the speed alone, one noisy run could leave the helper one seat).
    # No copies (they would take the helper's seats first, and how long they hold them is a matter of timing): only
    # batch jobs given outright, which is what is being looked at.
    pool = Pool("m", 4, [PROMPT] * 16, coordinator="front", rule=HelpTheWaiting(min_waiting=10**6, give_margin=1.5),
                when=lambda: "now", context_tokens=8, batch=True, helpers_by_curve=True, seat_rule=WithinBudget(10_000))

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 0.5) else None

    try:
        pool.on_loss = lambda: pool.look(present, pool.devices(), take_new=False)
        assert all(point.came(name, ARRIVAL) for name in "ab")  # each comes on its own threads, in seconds on a busy machine
        happened = pool.look(present, "ab")
        assert pool.made.serving.plan.chosen.stages[0].device == "a", happened
        seats = pool.made.serving.helpers["b"]
        assert seats > 1 and "b helps with" in happened[-1], happened
        answers = [pool.submit(f"job {n}", PROMPT, 40, kind="batch") for n in range(12)]
        # Once the line is long enough the helper is given batch jobs outright, several at once, as many as its seats.
        assert until(lambda: pool.queue.given["started"] - pool.queue.given["written"] >= 2, 30.0)

        def given_and_writing():  # a job given to the helper outright has tokens out, and is not done
            return any(job.given and job.helper == "b" and not job.finished and job.out.qsize() >= 2 for job in list(pool.queue._jobs.values()))
        assert until(given_and_writing, 30.0)
        servers["b"].close()  # and it leaves while writing them
        assert all([token for token, _ in answer] == expected(40) for answer in answers)
        assert sum(answer.carries for answer in answers) >= 1  # the one it was given, partly written, went on elsewhere
    finally:
        for server in servers.values():
            server.close()
        point.close()


def until(condition, seconds=10.0):
    deadline = _time.time() + seconds
    while not condition() and _time.time() < deadline:
        _time.sleep(0.005)
    return condition()


def test_jobs_carried_to_a_helper_still_writing_what_it_was_given_wait_for_its_seat_rather_than_fail():
    """The main line goes; the helper that was writing batch jobs given to it becomes the main line of the next
    layout, whose queue counts that seat free. A job carried there is refused a seat until the helper's own work
    ends: it waits, as for room, and is written whole, reading the same as alone."""
    from fjotur.front import Pool

    class Taking(FakeEngine):
        def __init__(self, seconds):
            super().__init__()
            self.seconds = seconds

        def run(self, *args, **kwargs):
            _time.sleep(self.seconds)
            return super().run(*args, **kwargs)

    point = MeetingPoint(SECRET)
    servers = {"a": AgentServer(DeviceAgent("a", Taking(0.002), 1000), SECRET, allowed_weights={"m"}, join=point.address),
               "b": AgentServer(DeviceAgent("b", Taking(0.006), 1000), SECRET, allowed_weights={"m"}, join=point.address)}
    assert all(point.came(name, ARRIVAL) for name in servers)  # here before the pool looks
    pool = Pool("m", 4, [PROMPT] * 16, coordinator="front", rule=HelpTheWaiting(patience=1.0, give_margin=1.5),
                when=lambda: "now", context_tokens=8, batch=True, helpers_by_curve=True)

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 0.5) else None

    try:
        pool.on_loss = lambda: pool.look(present, pool.devices(), take_new=False)
        pool.look(present, "ab")
        assert pool.made.serving.plan.chosen.stages[0].device == "a" and pool.made.serving.helpers["b"] > 1
        answers = [pool.submit(f"job {n}", PROMPT, 200, kind="batch") for n in range(12)]
        assert until(lambda: pool.queue.given["started"] > pool.queue.given["written"])  # b writes one it was given
        _time.sleep(0.1)
        servers["a"].close()  # and the main line goes, while b has about a second of its own job left
        assert all([token for token, _ in answer] == expected(200) for answer in answers)
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_a_device_back_with_work_no_queue_here_knows_of_is_cleared_and_the_model_is_laid_out_again(monkeypatch):
    """A device given up while it was still writing comes back with that work: the layout made over it is refused at
    first (its seat is taken), and the pool tries again until it is served, instead of staying unserved."""
    import threading

    import fjotur.front as front
    from fjotur.front import Pool

    monkeypatch.setattr(front, "LAY_OUT_AGAIN_S", 0.0)
    gate = threading.Event()
    gate.set()

    class Held(FakeEngine):  # computes only while the gate is open
        def run(self, *args, **kwargs):
            gate.wait(10)
            return super().run(*args, **kwargs)

    point = MeetingPoint(SECRET)
    agent = DeviceAgent("a", Held(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    assert point.came("a", ARRIVAL)  # here before the pool looks
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 0.5) else None

    try:
        pool.look(present, "a")
        assert pool.made is not None
        seats = pool.made.serving.main_seats
        pool.remove("a")  # taken for gone
        agent.assign([Slot("m", seats + 1, None, frozenset({WHOLE}))])  # as a layout before had it: one seat more
        gate.clear()
        for n in range(seats + 1):  # while it was gone it went on writing jobs nobody here knows of, in every seat
            threading.Thread(target=lambda n=n: list(generate([(agent, WHOLE)], f"left behind {n}", PROMPT, 5)), daemon=True).start()
        assert until(lambda: len(agent.live()["running"]) == seats + 1)
        happened = pool.look(present, "a")
        assert any(line.startswith("CAME a") for line in happened)
        assert pool.made is None and "already runs more" in pool.why_not, happened  # its work holds more seats than the layout gives
        gate.set()  # the stray work, told to stop, ends
        assert until(lambda: not agent.live()["running"])
        for _ in range(3):
            if pool.made is not None:
                break
            pool.look(present, "a")
        assert pool.made is not None, pool.why_not
        assert [token for token, _ in pool.submit("after", PROMPT, 6)] == expected(6)
    finally:
        gate.set()
        server.close()
        point.close()


def test_while_a_model_loads_what_the_pool_says_of_itself_does_not_wait_for_the_load():
    """Saying how the pool stands asks each device what it holds, and a device answers that only once the load it is
    doing has ended: asked while warming, the page was told nothing until the whole model was in, progress and
    devices that were ready included. While warming, what was last found is said instead."""
    import threading

    from fjotur.front import Pool

    gate = threading.Event()
    gate.set()

    class SlowToLoad(FakeEngine):
        def load(self, ref):
            gate.wait(10)
            return super().load(ref)

    point = MeetingPoint(SECRET)
    engine = SlowToLoad()
    server = AgentServer(DeviceAgent("a", engine, 1000), SECRET, allowed_weights={"m"}, join=point.address)
    assert point.came("a", ARRIVAL)  # here before the pool looks
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                idle_after=60.0)

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 0.5) else None

    try:
        pool.look(present, "a")
        pool.look(present, "a")  # cold holds nothing: what the layout gave it is let go
        assert pool.warmth.state == "cold" and not engine.loaded  # nothing in memory
        gate.clear()
        asking = threading.Thread(target=lambda: list(pool.submit("job", PROMPT, 4)), daemon=True)
        asking.start()
        assert until(lambda: pool.warmth.state == "warming")
        _time.sleep(0.2)  # its load has begun, and waits
        began = _time.monotonic()
        pool.holding()
        pool.try_contexts(most=1)  # what is weighed for the page neither waits for it nor holds the pool meanwhile
        assert pool.left_to_weigh and pool.load_ahead() == "warming"
        assert _time.monotonic() - began < 1.0  # not held up by the load
        gate.set()
        asking.join(10)
        assert pool.warmth.state == "warm" and pool.holding()["a"][0] > 0  # and asked again once it is in
        engine.room_bytes = lambda: 7 * 2**30  # what a card's driver leaves, as the device says it now
        assert pool.holding()["a"][2] == 7 * 2**30
    finally:
        gate.set()
        server.close()
        point.close()


def test_a_device_replaced_while_it_loads_the_model_ends_the_request_that_waited_and_the_next_one_is_answered(monkeypatch):
    """A device's process is ended while it loads the model for a request, and another comes under its name (a host
    starts its device again once the model's file is laid out to be mapped, whether or not it is loading). The
    front reaches its devices through a meeting point that runs as its own program, as an installed one does. The
    request that waited for the load is told at once that its line is lost; nothing is left held by the load, so
    the next look finds the new process, lays the model out on it, and the next request is answered."""
    import threading

    from fjotur import transport
    from fjotur.front import Pool
    from fjotur.jobs import LineLost
    from fjotur.transport import MeetingPointClient

    # (a load is waited for half an hour: where the front is not told, this test is to fail, not to wait that out)
    monkeypatch.setattr(transport, "LOADING_TIMEOUT", 8.0)

    gate = threading.Event()
    gate.set()

    class SlowToLoad(FakeEngine):
        def load(self, ref):
            gate.wait(30)
            return super().load(ref)

    coordinator = b"this run's coordinator secret"
    point = MeetingPoint(SECRET, coordinators={"c:front": coordinator})
    servers = [AgentServer(DeviceAgent("a", SlowToLoad(), 1000), SECRET, allowed_weights={"m"}, join=point.address)]
    client = MeetingPointClient(point.address, coordinator, "c:front")
    assert client.came("a", ARRIVAL)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="c:front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                idle_after=60.0)

    def present(name):
        return client.agent(name, wait=2) if client.came(name, 0.5) else None

    try:
        pool.look(present, "a", client.id_of, client.here)
        pool.look(present, "a", client.id_of, client.here)  # cold: the model is loaded when a request comes
        assert pool.warmth.state == "cold"
        gate.clear()
        ended = []

        def ask():
            try:
                ended.append(list(pool.submit("waits", PROMPT, 4)))
            except Exception as error:
                ended.append(error)

        asking = threading.Thread(target=ask, daemon=True)
        asking.start()
        assert until(lambda: pool.warmth.state == "warming")
        _time.sleep(0.2)  # its load has begun, and waits
        servers[0].close()  # the device's process ends in the middle of it
        asking.join(5)
        assert not asking.is_alive(), "the request still waits for a device that has ended"
        assert len(ended) == 1 and isinstance(ended[0], LineLost), ended
        gate.set()

        servers.append(AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address))
        happened: list[str] = []
        looking = threading.Thread(target=lambda: happened.extend(pool.look(present, "a", client.id_of, client.here)), daemon=True)
        looking.start()
        looking.join(ARRIVAL)
        assert not looking.is_alive(), "the look is held by the load that was lost"
        for _ in range(20):  # (the new process may not have been at the meeting point yet when that look asked for it)
            if any(line.startswith("PLACED") for line in happened):
                break
            _time.sleep(0.25)
            happened.extend(pool.look(present, "a", client.id_of, client.here))
        assert any(line.startswith("PLACED 4 layers on a") for line in happened) and pool.devices() == ["a"], happened
        assert [token for token, _ in pool.submit("next", PROMPT, 8)] == alone()
    finally:
        gate.set()
        for server in servers:
            server.close()
        point.close()


def test_a_batch_job_steps_aside_for_a_chat_and_goes_on_to_the_same_text():
    """One seat on the main line, a long batch job on it: a chat that comes is answered first, and the batch job,
    put in again with what it had written, ends with exactly the text it would have written alone."""
    there = Devices({"a": 1000})
    try:
        batch = there.pool.submit("batch", PROMPT, 60, kind="batch")
        first = [next(batch) for _ in range(5)]  # it is being written
        chat = there.pool.submit("chat", [8, 8], 10)
        chat_done = []
        threading_ = __import__("threading")
        reading = threading_.Thread(target=lambda: chat_done.append(([token for token, _ in chat], _time.monotonic())))
        reading.start()
        rest = [token for token, _ in batch]
        batch_done = _time.monotonic()
        reading.join(10)
        assert chat_done and chat_done[0][0] == expected(10, prompt=[8, 8])
        assert chat_done[0][1] < batch_done  # the chat did not wait for the batch job
        assert [token for token, _ in first] + rest == expected(60)  # and the batch job wrote on as if nothing happened
        assert batch.stepped_aside >= 1 and there.pool.queue.stepped_aside >= 1
    finally:
        there.close()


def test_a_cold_model_answers_once_its_main_line_has_loaded_without_waiting_for_a_slower_helper():
    from fjotur.front import Pool

    class LoadsSlowly(FakeEngine):
        def __init__(self, seconds):
            super().__init__()
            self.seconds = seconds

        def load(self, ref):
            _time.sleep(self.seconds)
            return super().load(ref)

    point = MeetingPoint(SECRET)
    servers = {"a": AgentServer(DeviceAgent("a", LoadsSlowly(0.0), 1000), SECRET, allowed_weights={"m"}, join=point.address),
               "b": AgentServer(DeviceAgent("b", Slow(), 1000), SECRET, allowed_weights={"m"}, join=point.address)}
    assert all(point.came(name, ARRIVAL) for name in servers)  # here before the pool looks
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                idle_after=60.0)

    def present(name):
        return point.agent(name, wait=2) if point.came(name, 0.5) else None

    try:
        pool.look(present, "ab")
        pool.look(present, "ab")  # cold: the rows are let go
        assert pool.made.serving.plan.chosen.stages[0].device == "a" and pool.warmth.state == "cold"
        servers["b"]._agent._engine.load = lambda ref, slow=servers["b"]._agent._engine.load: (_time.sleep(2.0), slow(ref))[1]
        began = _time.monotonic()
        answers = [pool.submit(f"j{n}", PROMPT, 6) for n in range(3)]
        first = next(answers[0])
        assert _time.monotonic() - began < 1.5  # the helper's two seconds were not waited for
        assert [first[0], *(token for token, _ in answers[0])] == expected(6)
        assert all([token for token, _ in answer] == expected(6) for answer in answers[1:])
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_a_device_process_of_the_same_build_is_not_measured_again_and_one_of_another_build_is(monkeypatch):
    """A device started again (a new process under its name) that says the same build keeps what was measured of the
    one before: no survey, no curve. One that says another build, or none, is measured anew."""
    import fjotur.front as front
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)
    surveyed = []
    real = front.survey
    monkeypatch.setattr(front, "survey", lambda cap, agent, *a, **k: (surveyed.append(agent.name), real(cap, agent, *a, **k))[1])

    def present(name):
        # Only devices that are here are asked for: each request may wait for one of its connections as long as a
        # busy machine takes to open it again.
        return point.agent(name, wait=ARRIVAL) if point.came(name, 0.5) else None

    def comes(build):
        server = AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, build=build)
        assert until(lambda: point.said_by("a").get("build") == build and point.came("a", 0))
        return server

    try:
        first = comes("build-1")
        pool.look(present, "a", point.id_of)
        assert surveyed == ["a"] and pool._cap.builds == {"a": "build-1"}
        for build, measured_again in (("build-1", False), ("build-2", True), (None, True)):
            first.close()
            assert until(lambda: not point.here("a", wait=0.1))  # it has gone
            pool.remove("a")
            first = comes(build)
            before = len(surveyed)
            happened = pool.look(present, "a", point.id_of)  # another process: another id
            assert any(line.startswith("CAME a") for line in happened), happened
            assert (len(surveyed) > before) == measured_again, build
            assert pool.made is not None
    finally:
        first.close()
        point.close()


def test_a_front_started_again_with_what_was_measured_read_back_does_not_measure_a_device_of_the_same_build(monkeypatch):
    import fjotur.front as front
    from fjotur import capability
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 1000), SECRET, allowed_weights={"m"}, join=point.address, build="b1")

    def present(name):
        # Only devices that are here are asked for: each request may wait for one of its connections as long as a
        # busy machine takes to open it again.
        return point.agent(name, wait=ARRIVAL) if point.came(name, 0.5) else None

    try:
        assert until(lambda: point.said_by("a").get("build") == "b1")
        first = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)
        first.look(present, "a", point.id_of)
        kept = capability.dumps(first._cap)  # what the front that stops leaves behind
        surveyed = []
        monkeypatch.setattr(front, "survey", lambda *a, **k: surveyed.append(1))
        again = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                     capabilities=capability.loads(kept))
        again.look(present, "a", point.id_of)
        assert surveyed == [] and again.made is not None  # laid out from what was read back
        assert [token for token, _ in again.submit("j", PROMPT, 6)] == expected(6)
    finally:
        server.close()
        point.close()


def test_a_long_prompt_read_in_pieces_says_how_far_through_the_front_and_not_again_once_carried_on():
    from fjotur.jobs import Reading

    prompt = [5, 6, 7, 8, 9, 10, 11]  # read two at a time: three pieces before the last one, which writes
    there = Devices({"a": 1000, "b": 1000}, read_in=2)
    try:
        assert there.pool.made.reads_in_pieces  # the fake devices said so with their timing
        answer, got, readings = there.pool.submit("job", prompt, 12), [], []
        for item in answer:
            if isinstance(item, Reading):
                assert not got, "progress comes before anything is written"
                readings.append((item.done, item.total))
                continue
            got.append(item[0])
            if len(got) == 3:
                there.servers[there.home()].close()  # carried on: its new line reads it all again, and says nothing of it
        assert readings == [(2, 7), (4, 7), (6, 7)] and answer.carries == 1
        assert got == expected(12, prompt=prompt)
    finally:
        there.close()


class Logged(Slow):
    """Says when each of its passes begins and ends, in one order kept for every device of a test (``log``)."""

    log, lock = [], __import__("threading").Lock()
    name = "?"

    def run(self, ref, job, **kwargs):
        with Logged.lock:
            Logged.log.append((self.name, "begin", job, self.tokens_read(ref, job)))
        try:
            return super().run(ref, job, **kwargs)
        finally:
            with Logged.lock:
                Logged.log.append((self.name, "end", job, self.tokens_read(ref, job)))


def split_line(**options):
    Logged.log = []
    there = Devices({"a": 200, "b": 200}, engine=Logged, peers=True, **options)  # cut over the two
    for name, engine in there.engines.items():
        engine.name = name
    stages = [stage.device for stage in there.pool.made.serving.plan.chosen.stages]
    assert len(stages) == 2
    return there, stages


def overlapped(stages, job):
    """Whether at some moment both devices of the line were in the middle of a pass of ``job``."""
    inside = {device: 0 for device in stages}
    for device, what, name, _ in Logged.log:
        if name != job or device not in inside:
            continue
        inside[device] += 1 if what == "begin" else -1
        if all(inside.values()):
            return True
    return False


def test_a_long_prompt_over_two_devices_is_read_overlapping_and_writes_what_one_pass_writes(monkeypatch):
    from fjotur.jobs import Reading

    prompt = list(range(5, 16))  # eleven positions, two a piece: five pieces before the last
    there, stages = split_line(read_in=2)
    try:
        answer, got, readings = there.pool.submit("job", prompt, 8), [], []
        for item in answer:
            if isinstance(item, Reading):
                readings.append(item.done)
            else:
                got.append(item[0])
        assert got == expected(8, prompt=prompt) and readings == [2, 4, 6, 8, 10]
        assert overlapped(stages, "job")
    finally:
        there.close()
    monkeypatch.setattr("fjotur.coordinate.waits_in_order", lambda line: False)  # each piece down the line before the next
    there, stages = split_line(read_in=2)
    try:
        got = [item[0] for item in there.pool.submit("again", prompt, 8) if not isinstance(item, Reading)]
        assert got == expected(8, prompt=prompt) and not overlapped(stages, "again")
    finally:
        there.close()


def test_a_reader_that_goes_away_in_the_middle_of_a_long_prompt_leaves_nothing_waiting_on_any_device():
    import threading

    from fjotur.jobs import Reading

    class Gated(Logged):
        go = threading.Event()

        def run(self, ref, job, **kwargs):
            if self.name == "held":
                Gated.go.wait(10)
            return super().run(ref, job, **kwargs)

    Logged.log = []
    Gated.go.clear()
    there = Devices({"a": 200, "b": 200}, engine=Gated, peers=True, read_in=2)
    try:
        first, second = [stage.device for stage in there.pool.made.serving.plan.chosen.stages]
        there.engines[second].name = "held"  # the later device holds its first piece: the others wait behind it
        answer = there.pool.submit("job", list(range(5, 16)), 8)
        reader = threading.Thread(target=lambda: next(answer, None), daemon=True)
        reader.start()
        _time.sleep(0.5)
        answer.close()  # the reader goes away while the prompt is being read
        Gated.go.set()
        deadline = _time.monotonic() + 5
        while _time.monotonic() < deadline and any(agent._waiting or agent._working for agent in there.agents.values()):
            _time.sleep(0.05)
        assert not any(agent._waiting for agent in there.agents.values())
        assert not any(agent._working for agent in there.agents.values())
    finally:
        Gated.go.set()
        there.close()


class Held(FakeEngine):
    """Once ``holding``, holds every pass until let go (``go``), so that whoever reads the answer is left waiting for a
    token. Not before: the pool's survey of the device runs passes of its own."""

    def __init__(self, *args, **kwargs):
        import threading

        super().__init__(*args, **kwargs)
        self.holding, self.go, self.waiting = False, threading.Event(), threading.Event()

    def run(self, *args, **kwargs):
        if self.holding:
            self.waiting.set()
            self.go.wait(10)
        return super().run(*args, **kwargs)


def test_an_answer_closed_from_another_thread_while_its_reader_waits_wakes_the_reader_and_frees_the_device():
    import threading

    there = Devices({"a": 1000}, engine=Held, carry_wait=5.0)
    there.engines["a"].holding = True
    try:
        answer, ended = there.pool.submit("job", PROMPT, 6), threading.Event()

        def read():  # as the entry reads a reply, on a thread of its own
            for _ in answer:
                pass
            ended.set()

        threading.Thread(target=read, daemon=True).start()
        assert there.engines["a"].waiting.wait(5)  # the device is held in a pass: the reader waits for a token
        answer.close()  # its caller went away
        assert ended.wait(2)  # woken at once, not when the device is let go
        there.engines["a"].go.set()
        assert [token for token, _ in there.pool.submit("after", PROMPT, 6)] == expected(6)
    finally:
        there.engines["a"].go.set()
        there.close()


def test_a_curve_the_budget_ended_is_measured_again_once_the_budget_is_larger():
    from fjotur.front import budget_outgrew
    from fjotur.place import Concurrency, KeepShare, WithinBudget

    cut = Concurrency(True, {1: 30.0, 2: 35.0, 4: 60.0}, "a", None, cut_at_ms=50.0)
    assert budget_outgrew(cut, WithinBudget(80.0))
    assert not budget_outgrew(cut, WithinBudget(50.0)) and not budget_outgrew(cut, KeepShare())
    assert not budget_outgrew(Concurrency(True, {1: 30.0, 2: 35.0}, "a", None), WithinBudget(80.0))


def test_a_piece_waits_longer_on_a_device_where_more_jobs_share_the_line(monkeypatch):
    from fjotur import coordinate
    from fjotur.contract import Output

    waits = {}

    def one_pass(line, job, tokens, *, sampling, at, wait_for):
        waits.setdefault(job, []).append(wait_for)
        return Output(tokens=(1,), read=at + len(tokens))

    monkeypatch.setattr(coordinate, "one_pass", one_pass)
    monkeypatch.setattr(coordinate, "waits_in_order", lambda line: True)
    line = [object(), object()]
    coordinate.read_only(line, "alone", list(range(20)), read_in=4, start=0)
    coordinate.read_only(line, "shared", list(range(20)), read_in=4, start=0, sharing=8)
    assert set(waits["shared"]) == {8 * waits["alone"][0]} and waits["alone"][0] > 0


def test_an_interactive_job_reckoned_to_wait_too_long_for_a_seat_is_told_to_come_back_and_a_batch_job_is_not():
    from fjotur.front import Pool
    from fjotur.jobs import Busy

    class Full:
        def expected_wait(self):
            return 300.4

    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                busy_after=120.0)
    pool.queue = Full()
    with pytest.raises(Busy) as refused:
        pool.submit("one", PROMPT, 8)
    assert refused.value.retry_after == 300
    with pytest.raises(Exception) as waited:  # put in as ever: this stand-in queue then fails it some other way
        pool.submit("two", PROMPT, 8, kind="batch")
    assert not isinstance(waited.value, Busy)
    pool._busy_after = 0  # off: however long the wait
    with pytest.raises(Exception) as waited:
        pool.submit("three", PROMPT, 8)
    assert not isinstance(waited.value, Busy)


def test_whoever_asks_again_as_an_answer_ends_waits_in_line_and_is_told_to_come_back_only_while_one_is_written():
    """Through the pool, as a coding tool does it: five minutes an answer, the seat not yet given up as the next comes."""
    import threading

    from fake_engine import Stepped

    from fjotur.front import Pool
    from fjotur.jobs import Busy, JobQueue

    engine = Stepped()
    m = device_of(engine)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=64, busy_after=120.0)
    line = pool.queue = JobQueue(HelpTheWaiting(), [(m, ChunkRef("m"))], 1)
    line._held_for.extend([300.0] * 3)
    pool._start = lambda job, tokens, most, sampling, stop, kind, *more, **said: (line.submit(job, tokens, most, sampling, stop, kind), [], line)
    pool.made = object()
    let, idle = threading.Event(), m.idle
    m.idle = lambda *asked: let.wait(10) and idle(*asked)
    first = pool.submit("a", PROMPT, 4)
    with pytest.raises(Busy) as refused:  # it is being written
        pool.submit("too soon", PROMPT, 4)
    assert refused.value.retry_after == 150
    engine.let(4)
    assert len(list(first)) == 4
    second = pool.submit("b", PROMPT, 4)  # its seat is not free yet
    assert line.waiting() == ["b"]
    engine.let(4)
    let.set()
    assert len(list(second)) == 4


def device_of(engine):
    agent = DeviceAgent("m", engine, 1000)
    agent.assign([Slot("0", 1, None, frozenset({ChunkRef("m")}))])
    return agent


def test_each_model_served_has_its_own_context_where_one_is_given():
    from fjotur.front import contexts_of

    served = ["Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.5-4B"]
    assert contexts_of(served, [], 8192) == {"Qwen/Qwen4-35B-A3B": 8192, "Qwen/Qwen3.5-4B": 8192}
    assert contexts_of(served, ["Qwen/Qwen3.5-4B=32768"], 8192) == {"Qwen/Qwen4-35B-A3B": 8192, "Qwen/Qwen3.5-4B": 32768}
    for wrong in ("Qwen/Other=4096", "Qwen/Qwen3.5-4B=many", "Qwen/Qwen3.5-4B=0", "Qwen/Qwen3.5-4B"):
        with pytest.raises(ValueError, match="--context-of"):
            contexts_of(served, [wrong], 8192)


def test_each_context_is_weighed_for_whether_the_model_would_fit_and_only_again_once_the_devices_change(capsys):
    point = MeetingPoint(SECRET)
    agent = DeviceAgent("a", FakeEngine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    from fjotur.front import Pool

    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)
    try:
        assert point.came("a", ARRIVAL)
        happened = pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert happened[-1].startswith("PLACED")
        seats = pool.made.serving.main_seats
        tried = pool.try_contexts((8, 10**9))
        assert tried[8] == {"fits": True, "seats": seats, "kept": 0, "devices": ["a"]}
        assert tried[10**9]["fits"] is False and tried[10**9]["why"]
        assert pool.made.serving.main_seats == seats and [slot.name for slot in agent.table] == ["m"]  # nothing changed by weighing
        assert pool.try_contexts((8, 10**9)) == tried and capsys.readouterr().out.count("CONTEXTS of m weighed") == 1
    finally:
        server.close()
        point.close()


def two_that_hold_it_together(point, build=None):
    return [AgentServer(DeviceAgent(name, FakeEngine(), 10**6), SECRET, allowed_weights={"m"}, join=point.address, build=build) for name in "ab"]


def cut_over_two(asked, build=None):
    """Two devices that reach each other, neither holding the model with a request of 32,768 positions, both
    together holding that and no more; a pool asked for ``asked`` positions a request, nothing measured before."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    servers = two_that_hold_it_together(point, build)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=asked, probe=2, peers=True)
    for name in "ab":
        assert point.came(name, ARRIVAL)
    return point, servers, pool, lambda: pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None,
                                                   [*sorted(point.waiting()), *pool.devices()], point.id_of, point.here)


def test_a_context_longer_than_devices_cut_between_them_hold_is_served_at_the_longest_they_do_from_the_first_layout():
    """A model asked to be served for a context its devices do not hold is served for the longest they do. Which
    that is, is found by weighing layouts, and a cut between two devices is not weighed without the link between
    them: where the links were put only as the layout itself was made, every context was weighed as not fitting,
    the asked one was kept, and the pool said it could not serve the model for as long as those devices were here.
    So it was for a front with nothing measured before, and for one whose devices came back as another build (a
    host updated while the front ran): what was measured of them, their links too, is forgotten then."""
    point, servers, pool, look = cut_over_two(131072)
    try:
        happened = look()
        assert [line for line in happened if line.startswith(("PLACED", "CANNOT"))][0].startswith("PLACED"), happened
        assert pool.offered()[0] == 32768 and len(pool.made.serving.plan.chosen.stages) == 2
    finally:
        for server in servers:
            server.close()
        point.close()


def test_devices_that_come_back_as_another_build_are_served_at_the_longest_context_they_hold_as_before_they_went():
    """What happened to a pool that ran: both devices of a model served at a shorter context than asked went as
    their host was updated, and came back under their names as another build. What was measured of them is
    forgotten then, the links between them too, and the model was not served again until the front was restarted."""
    import time

    point, servers, pool, look = cut_over_two(131072, build="before the update")
    try:
        look()
        assert pool.offered()[0] == 32768
        for server in servers:
            server.close()
        deadline = time.monotonic() + ARRIVAL
        while pool.devices() and time.monotonic() < deadline:
            look()
        assert not pool.devices() and pool.made is None
        servers = two_that_hold_it_together(point, build="after it")
        for name in "ab":
            assert point.came(name, ARRIVAL)
        happened = look()
        assert pool.made is not None and pool.offered()[0] == 32768, happened
    finally:
        for server in servers:
            server.close()
        point.close()


def one_asked_for(asked, memory):
    """A pool of one device with so much memory, asked to serve its model for ``asked`` positions a request."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), memory), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=asked)
    assert point.came("a", ARRIVAL)
    pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
    return point, server, pool


def test_a_context_longer_than_the_devices_hold_is_served_down_to_the_shortest_tried_and_for_none_shorter():
    """A model asked for more than its devices hold is served for the longest of the contexts tried that they do
    hold, down to 8,192. For none shorter, though an owner may choose 4,096 and 2,048: a model served for less than
    was asked stays so once its devices hold more, until one comes or goes, so devices that hold less than 8,192 at
    the moment of a layout leave it unserved, and it is laid out again every so often."""
    point, server, pool = one_asked_for(131072, 300_000)  # four requests of 8,192 positions are held, of 16,384 not
    try:
        assert pool.made is not None and pool.offered()[0] == 8192 and pool.asked_context == 131072
    finally:
        server.close()
        point.close()
    point, server, pool = one_asked_for(131072, 200_000)  # of 4,096 positions, and of 8,192 not
    try:
        assert pool.made is None and pool.why_not.startswith("not even for 8192 positions a request (131072 were asked): "), pool.why_not
    finally:
        server.close()
        point.close()


def test_a_context_longer_than_the_models_file_reads_says_not_even_the_shortest_where_no_shorter_one_is_held():
    """Asked for more positions than the model's file has, a pool was told to lengthen the file or lower the
    context. Where its devices hold the model for none of the shorter contexts either, lowering it serves nothing:
    what is in the way is memory, and that is what is said, as for a context the file does have."""
    from fjotur.front import Pool

    def asked_past_the_file(memory):
        point, engine = MeetingPoint(SECRET), FakeEngine()
        engine.most_positions = 131072  # the model's file reads so many, and 262,144 are asked
        server = AgentServer(DeviceAgent("a", engine, memory), SECRET, allowed_weights={"m"}, join=point.address)
        pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=262144)
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        return point, server, pool

    point, server, pool = asked_past_the_file(300_000)  # (as in the test before: 8,192 positions are held)
    try:
        assert pool.made is not None and pool.offered()[0] == 8192
    finally:
        server.close()
        point.close()
    point, server, pool = asked_past_the_file(200_000)  # and here not even those
    try:
        assert pool.made is None and pool.why_not.startswith("not even for 8192 positions a request (262144 were asked): "), pool.why_not
        assert "lower the context" not in pool.why_not
        # (and whoever asks with a key is told the kind of cause, of the shortest context too: memory, not length)
        assert pool.why_not_briefly.startswith("the pool's devices do not have the memory for it"), pool.why_not_briefly
    finally:
        server.close()
        point.close()


def test_a_model_no_context_fits_for_is_said_not_served_once_not_at_every_time_it_is_laid_out_again(monkeypatch):
    """A model that is not served is laid out again every so often, and that is said only when it comes out
    otherwise. Where no context tried is held, the reason kept is said of the shortest one while the layout's own
    error is of the one asked: compared with each other they never read the same, and the line was said again at
    every try, four a minute for as long as the devices held too little."""
    import fjotur.front as front

    from fjotur.front import Pool

    monkeypatch.setattr(front, "LAY_OUT_AGAIN_S", 0.0)  # every look tries again
    for asked in (131072, 8192):  # the reason said of the shortest context, and the layout's own
        point = MeetingPoint(SECRET)
        device = DeviceAgent("a", FakeEngine(), 200_000)  # of 4,096 positions are held, of 8,192 not
        server = AgentServer(device, SECRET, allowed_weights={"m"}, join=point.address)
        pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=asked)

        def look():
            return pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)

        try:
            assert point.came("a", ARRIVAL)
            first = look()
            assert pool.made is None and len(first) == 2 and first[-1].startswith("CANNOT SERVE: "), (asked, first)  # said once, as it comes
            assert pool.why_not.startswith("not even for 8192 positions") == (asked != 8192), pool.why_not
            again = [look() for _ in range(3)]
            assert again == [[], [], []] and pool.made is None, (asked, again)

            def cannot():
                raise RuntimeError("the guesser's file is not readable")

            cannot_guess, pool._cannot_guess = pool._cannot_guess, cannot  # not served for another reason: said, once
            assert [look(), look()] == [["CANNOT SERVE: the guesser's file is not readable"], []], asked
            pool._cannot_guess = cannot_guess
            assert len(look()) == 1 and pool.made is None, asked  # and for the first again: said, as it is another
            device._memory = 300_000  # (what took the rest of it has gone) and once it comes out otherwise, that is said
            said = look()
            assert len(said) == 1 and said[0].startswith("PLACED ") and pool.offered()[0] == 8192, (asked, said)
        finally:
            server.close()
            point.close()


def test_a_model_no_context_fits_for_says_so_of_the_shortest_one_and_what_was_asked():
    """Where the devices hold the model for no context at all, the reason given is the one for the shortest
    context, with what was asked beside it: said of the asked context alone it reads as if a shorter one would do,
    and what it says would make it fit is far more than what would."""
    import time

    point, server, pool = one_asked_for(131072, 20_000)
    try:
        assert pool.made is None
        assert pool.why_not.startswith("not even for 8192 positions a request (131072 were asked): "), pool.why_not
        assert "at 8192 positions" in pool.why_not and "at 131072 positions" not in pool.why_not
        # Only not fitting is said so: a layout that fails for another reason keeps that reason's own words.
        def cannot():
            raise RuntimeError("the guesser's file is not readable")

        cannot_guess, pool._cannot_guess = pool._cannot_guess, cannot
        with pytest.raises(RuntimeError):
            pool.lay_out()
        assert pool._none_held is not None and pool.why_not == "the guesser's file is not readable", pool.why_not
        pool._cannot_guess = cannot_guess
        server.close()
        deadline = time.monotonic() + ARRIVAL
        while pool.devices() and time.monotonic() < deadline:
            pool.look(lambda name: None, ["a"], point.id_of, point.here)
        assert not pool.devices() and pool.why_not == "no device is here"
    finally:
        server.close()
        point.close()


def test_a_model_not_laid_out_for_a_reason_that_is_no_matter_of_length_is_not_said_to_fit_for_no_length():
    """A model that reads a table by its tokens begins on a device whose engine computes that step. Where none
    does, it is laid out for no context, and the reason is the same for each: said as "not even for 8,192 positions"
    it read as memory its owner might find, where no length of context would serve it on those devices."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    engine = FakeEngine()
    engine.table = 2  # (the model reads a table before its third layer, and this engine does not compute that step)
    server = AgentServer(DeviceAgent("a", engine, 10**6), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=131072)
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.made is None and pool.why_not.startswith("m cannot begin on any of these devices"), pool.why_not
    finally:
        server.close()
        point.close()


def test_a_context_no_layout_was_found_for_is_weighed_again_at_the_next_layout_not_remembered_as_none():
    """What the devices hold is weighed again only once they or the asked context change, where a context was
    found. Where none was (a device still finishing work, memory not yet given back, something not yet measured),
    the layout is tried again every so often: with "none" remembered for those devices, each try was for the asked
    context again, and failed again."""

    point, servers, pool, look = cut_over_two(131072)
    weigh = pool._fit
    try:
        def not_yet(agents, tokens):
            raise NotAssembled("b is still giving memory back")

        pool._fit = not_yet
        assert [line for line in look() if line.startswith(("PLACED", "CANNOT"))][0].startswith("CANNOT SERVE")
        pool._fit = weigh
        pool.lay_out()
        assert pool.offered()[0] == 32768
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_context_found_to_fit_is_weighed_again_once_a_layout_for_it_fails_not_kept_for_what_the_devices_held_then():
    """What the devices hold is weighed only once for a set of devices and an asked context, and what a device
    holds changes with neither: another model's rows on it, another program's memory. With the context found then
    kept, a layout that no longer fit failed for that same context at every try after, though a shorter one fit,
    and the model was not served for as long as those devices were here."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    device = DeviceAgent("a", FakeEngine(), 600_000)  # four requests of 16,384 positions are held, of 32,768 not
    server = AgentServer(device, SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=131072)
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.made is not None and pool.offered()[0] == 16384
        device._memory = 300_000  # (as much of it is taken by something else: 8,192 positions are held, 16,384 not)
        with pytest.raises(NoPlacement):
            pool.lay_out()
        assert pool.lay_out() is pool.made and pool.offered()[0] == 8192 and pool.asked_context == 131072
    finally:
        server.close()
        point.close()


def test_a_length_asked_for_again_is_weighed_anew_not_served_as_short_as_the_devices_once_held():
    """A model served for less than was asked, as its device held no more then, stays so while it is served and its
    devices are the same: what they hold is not weighed again by itself. Its owner asking for the length again is
    what weighs it anew; with the context found before kept, the length was taken as it fit and the model laid out
    for the shorter one all the same."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    device = DeviceAgent("a", FakeEngine(), 300_000)  # four requests of 8,192 positions are held, of 16,384 not
    server = AgentServer(device, SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=16384)
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.made is not None and pool.offered()[0] == 8192 and pool.asked_context == 16384
        device._memory = 600_000  # (what took the rest of it has gone)
        assert pool.lay_out() is pool.made and pool.offered()[0] == 8192
        assert pool.set_context(16384) is pool.made and pool.offered()[0] == 16384
    finally:
        server.close()
        point.close()


def test_a_length_served_shorter_while_a_device_is_away_is_the_one_asked_for_again_once_it_is_back():
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    servers = {name: AgentServer(DeviceAgent(name, FakeEngine(), memory), SECRET, allowed_weights={"m"}, join=point.address)
               for name, memory in (("a", 300_000), ("b", 600_000))}  # a alone holds four requests of 8,192 positions, and not of 16,384
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=16384)
    agent = lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None  # noqa: E731
    look = lambda *names: pool.look(agent, list(names), point.id_of, point.here)  # noqa: E731
    try:
        assert all(point.came(name, ARRIVAL) for name in servers)
        look("a", "b")
        assert pool.offered()[0] == 16384
        servers.pop("b").close()
        until(lambda: (look("a"), pool.made is not None and pool.offered()[0] == 8192)[1])
        assert pool.asked_context == 16384
        servers["b"] = AgentServer(DeviceAgent("b", FakeEngine(), 600_000), SECRET, allowed_weights={"m"}, join=point.address)
        until(lambda: (look("a", "b"), pool.made is not None and pool.offered()[0] == 16384)[1])
    finally:
        for server in servers.values():
            server.close()
        point.close()


@pytest.mark.parametrize("memory, seats, found", [(1000, 1, None), (1000, 3, {"seats": 1, "kept": 1}), (700, 2, None), (4000, 2, None)])
def test_a_pool_that_keeps_no_conversation_says_with_how_many_at_once_it_would(memory, seats, found):
    """With one at once (1000) it keeps one already; with three the same memory keeps none, and would with one."""
    point, server, pool, _ = _keeping(memory, 0, main_seats=seats)
    try:
        pool.try_contexts((8,))
        assert pool.made is not None and (pool.kept == 0) == (memory == 700 or seats == 3), pool.kept_why
        assert pool.kept_if == found
    finally:
        server.close()
        point.close()


@pytest.mark.parametrize("keep, shorter", [(1, True), (None, False)])
def test_a_context_shorter_for_the_conversations_a_pool_is_told_to_keep_is_said_to_be_for_them(keep, shorter):
    """The device holds a request of 16,384 positions with nothing kept, and one of 8,192 with a conversation kept."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 800_000), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=16384, keep=keep)
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        pool.try_contexts((8192,))
        assert pool.made is not None and pool.offered()[0] == (8192 if shorter else 16384), pool.why_not
        assert pool.context_for_kept is shorter
        if shorter:
            pool.asked_context = 131072  # which they would not hold with none kept either: not for that
            pool._tried_for = None
            pool.try_contexts((8192,))
            assert pool.context_for_kept is False
    finally:
        server.close()
        point.close()


def test_a_front_asked_where_its_threads_stand_says_each_with_the_call_it_waits_in_and_asks_its_devices_nothing():
    """A front whose host takes it for stuck is started again, and what it waited on went with it. Asked first, it
    says every thread of it and the calls that thread stands in, and does nothing more for that line: only a change
    written to it is followed by what a change is followed by."""
    import threading
    import time

    from fjotur.front import hear

    let_go, there = threading.Event(), threading.Event()

    def asks_a_device_that_never_answers():
        there.set()
        let_go.wait(30)

    watch = threading.Thread(target=asks_a_device_that_never_answers, name="the watch", daemon=True)
    watch.start()
    said, changed = [], []
    try:
        assert there.wait(5)
        for _ in range(200):  # the thread has said it is there a moment before it waits
            said.clear()
            hear(['{"threads": true}\n'], {}, None, said.append, lambda: changed.append("asked"))
            if "let_go.wait(30)" in said[0]:
                break
            time.sleep(0.01)
    finally:
        let_go.set()
        watch.join(5)
    assert len(said) == 1 and changed == []
    assert said[0].startswith("THREADS of process ") and said[0].endswith("\nTHREADS END")
    of_the_watch = said[0][said[0].index("-- the watch"):].split("\n-- ")[0]
    assert "asks_a_device_that_never_answers" in of_the_watch and "let_go.wait(30)" in of_the_watch
    assert "-- MainThread" in said[0] and "test_a_front_asked_where_its_threads_stand" in said[0]  # the thread that was asked, too
    said.clear()
    hear(['{"threads": false}\n', "\n", '{"threads": 1}', '{"threads": true, "context": {"m": 16}}'], {}, None, said.append,
         lambda: changed.append("changed"))
    assert [line.split(":")[0] for line in said] == ["NOT DONE (not a change this front knows)"] * 2 + ["NOT DONE context m=16"]
    assert changed == ["changed"] * 3  # (a line that is no ask is a change, done or not, as before)


def test_how_many_at_once_is_written_to_the_front_kept_with_another_context_and_refused_where_it_cannot_fit():
    from fjotur.front import Pool, said_to_front

    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 4000), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, keep=None, keep_common=0, batch=True)

    class Entry:
        def set_context(self, model, tokens, back=None):
            self.told = (model, tokens)

    entry = Entry()
    tell = lambda line: said_to_front(line, {"m": pool}, entry)  # noqa: E731
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.asked_seats is None
        said = tell('{"seats": {"m": 2}}')
        assert said.startswith("SEATS m: 2 at once, laid out again") and pool.made.serving.main_seats == 2 == pool.asked_seats and entry.told == ("m", 8)
        assert [token for token, _ in pool.submit("job", PROMPT, 8)] == alone()
        weighed, told = [], []
        pool.on_searched = lambda: told.append(len(weighed))
        while len(weighed) < 20 and (not weighed or pool.left_to_weigh):  # one more at each look
            pool.try_contexts((8, 16), most=1)
            weighed.append((len(pool._tried), len(pool.seat_choices)))
        assert weighed == [(1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]
        assert set(told) == set(range(6)) and len(told) > 6  # told at every search, not once for each weighed
        found = pool.try_contexts((8, 16))
        assert found[8]["seats"] == 2  # a context is weighed for as many at once
        assert set(pool.seat_choices) == {1, 2, 3, 4} and pool.seat_choices[2] == {"fits": True, "kept": pool.kept}
        assert pool.seat_choices[1]["kept"] >= pool.seat_choices[2]["kept"]
        assert tell('{"context": {"m": 16}}').startswith("CONTEXT m") and pool.made.serving.main_seats == 2  # it stays with another context
        before = pool.made
        said = tell('{"seats": {"m": 400}}')
        assert said.startswith("NOT DONE seats m=400: ") and pool.asked_seats == 2 and pool.context == 16 and pool.made.serving.main_seats == 2
        assert before is not None
        for bad in ('{"seats": {"m": 0}}', '{"seats": {"m": true}}', '{"seats": {"other": 1}}', '{"seats": 3}'):
            assert tell(bad).startswith("NOT DONE")
    finally:
        server.close()
        point.close()


def test_with_less_memory_a_pool_takes_fewer_at_once_before_it_takes_shorter_requests_and_goes_back_by_itself():
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    here = {"a": 700_000, "b": 3_000_000}  # a alone holds one request of 16,384 positions, or two of 8,192
    servers = {name: AgentServer(DeviceAgent(name, FakeEngine(), memory), SECRET, allowed_weights={"m"}, join=point.address) for name, memory in here.items()}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=16384, batch=True)
    agent = lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None  # noqa: E731
    look = lambda *names: pool.look(agent, list(names), point.id_of, point.here)  # noqa: E731
    served = lambda: (pool.offered()[0], pool.made.serving.main_seats) if pool.made is not None else None  # noqa: E731
    try:
        assert all(point.came(name, ARRIVAL) for name in servers)
        look("a", "b")
        pool.set_seats(4)
        assert served() == (16384, 4) and pool.asked_seats == 4
        servers.pop("b").close()
        until(lambda: (look("a"), served() == (16384, 1))[1])
        assert pool.asked_seats == 4 and [token for token, _ in pool.submit("job", PROMPT, 8)] == alone()
        with pytest.raises((NotAssembled, NoPlacement)):
            pool.set_seats(3)  # asked for now, and not to be had: refused, and what was asked before stands
        assert served() == (16384, 1) and pool.asked_seats == 4
        assert pool.whole_again_at is None
        pool.back_at = 1234.0  # (as where b is lent in its hours: ``follow_hours``)
        assert pool.whole_again_at == 1234.0
        pool.back_at = None
        pool.set_context(8192)  # its owner chooses another length meanwhile: four are still what they asked for
        assert pool.offered()[0] == 8192 and pool.made.serving.main_seats < 4 == pool.asked_seats
        servers["b"] = AgentServer(DeviceAgent("b", FakeEngine(), here["b"]), SECRET, allowed_weights={"m"}, join=point.address)
        until(lambda: (look("a", "b"), served() == (8192, 4))[1])
    finally:
        for server in servers.values():
            server.close()
        point.close()


def test_a_pool_started_with_a_number_it_cannot_hold_serves_fewer_at_once():
    """As one whose settings say four and whose front did not take it, or that starts while a machine is away."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 700_000), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=16384, main_seats=4, batch=True)
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.made is not None and pool.offered()[0] == 16384 and pool.made.serving.main_seats == 1 and pool.asked_seats == 4
    finally:
        server.close()
        point.close()


def test_how_many_at_once_each_model_takes_is_said_model_by_model():
    from fjotur.front import seats_of

    assert seats_of(["a", "b"], ["b=2"], None) == {"a": None, "b": 2} and seats_of(["a"], ["a=auto"], 4) == {"a": None}
    for bad in ("c=1", "a=0", "a=x", "a"):
        with pytest.raises(ValueError):
            seats_of(["a"], [bad], None)


def test_a_context_written_to_the_front_lays_the_model_out_again_and_one_that_cannot_fit_leaves_it_as_it_was():
    from fjotur.front import Pool, said_to_front

    point = MeetingPoint(SECRET)
    agent = DeviceAgent("a", FakeEngine(), 1000)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)

    class Entry:
        def __init__(self):
            self.contexts = {}

        def set_context(self, model, tokens, back=None):
            self.contexts[model] = tokens

    entry = Entry()
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        before = pool.made
        said = said_to_front('{"context": {"m": 16}}\n', {"m": pool}, entry)
        assert said.startswith("CONTEXT m: 16 positions a request, laid out again") and pool.context == 16 and entry.contexts == {"m": 16}
        assert pool.made is not before and all(slot.room == 16 for slot in agent.table)
        assert [token for token, _ in pool.submit("job", PROMPT, 8)] == alone()
        said = said_to_front('{"context": {"m": 1000000000}}', {"m": pool}, entry)
        assert said.startswith("NOT DONE context m=1000000000") and said.endswith("it stays at 16")
        assert pool.context == 16 and entry.contexts == {"m": 16} and pool.made is not None
        assert said_to_front('{"context": {"other": 16}}', {"m": pool}, entry).startswith("NOT DONE context other=16")
        assert said_to_front("not json", {"m": pool}, entry).startswith("NOT DONE (not a change")
        assert said_to_front("\n", {"m": pool}, entry) == ""
    finally:
        server.close()
        point.close()


def test_a_job_no_device_had_room_for_is_told_without_its_name_and_with_the_devices_numbers():
    from fjotur.engine import NoRoom
    from fjotur.front import no_room_here

    said = no_room_here(NoRoom("job-1+2: the card has no memory of its own left for a job to remember 4096 positions "
                               "(it stands at 2048 tokens read)"), 60)
    assert isinstance(said, LineLost) and said.code == "no_room" and (said.positions, said.read) == (4096, 2048)
    assert str(said).startswith("no device had room for this request within 60 s: the card has") and "job-1" not in str(said)
    plain = no_room_here(NoRoom("job-3: state for job-3: no room"), 60)
    assert (plain.positions, plain.read) == (None, None)


class CardOutOfRoom(FakeEngine):
    """Takes what it is lent by its account, then runs out of the card's own memory loading one chunk: as a card
    whose driver leaves less than it lends does on the last piece of a deep probe."""

    def __init__(self, too_big, **kwargs):
        super().__init__(**kwargs)
        self.too_big = too_big

    def load(self, ref):
        from fjotur.engine import EngineError

        if ref == self.too_big:
            raise EngineError("the card has 0.36 GiB of its own memory free, and this piece of the model takes 1.34")
        return super().load(ref)


class CardWithNoRoomForAJob(FakeEngine):
    """Loads a chunk and then has none of the card's own memory left for a job to read with it: as a card does that
    was lent nearly all it has, on a probe deep enough to fill what it was lent."""

    def __init__(self, too_big, **kwargs):
        super().__init__(**kwargs)
        self.too_big = too_big

    def run(self, ref, job, **kwargs):
        from fjotur.engine import NoRoom

        if ref == self.too_big:
            raise NoRoom(f"{job}: the card has no memory of its own left for another job")
        return super().run(ref, job, **kwargs)


@pytest.mark.parametrize("how", ["refused before loading", "runs out while loading", "loads and has no room for the job that times it"])
def test_a_device_that_will_not_load_half_the_model_to_be_timed_is_timed_shallower_and_taken(how):
    from fjotur.contract import Part
    from fjotur.measure import TRUSTED_PROBE_LAYERS

    half = ChunkRef("m", Part(0, 20, reads_tokens=True, gives_scores=False))
    point = MeetingPoint(SECRET)
    engine = {"refused before loading": lambda: FakeEngine(sizes={half: 10**9}), "runs out while loading": lambda: CardOutOfRoom(half),
              "loads and has no room for the job that times it": lambda: CardWithNoRoomForAJob(half)}[how]()
    agent = DeviceAgent("a", engine, 10**6)  # half the model's 40 layers: more than it lends
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    try:
        made, queue = bring_up({"a": point.agent("a", wait=5)}, "m", 40, [PROMPT] * 2, coordinator="front",
                               rule=HelpTheWaiting(), when="now", context_tokens=8, peers=False)
        assert [stage.layers for stage in made.serving.plan.chosen.stages] == [40]
        timed = {ref.part.last_layer for ref in engine.loads if ref.part.first_layer == 0 and not ref.part.gives_scores}
        assert TRUSTED_PROBE_LAYERS in timed
    finally:
        server.close()
        point.close()


def test_a_device_that_loads_only_a_few_layers_is_timed_with_as_many_as_it_loads_and_one_that_loads_none_says_why():
    from fjotur.agent import AgentError
    from fjotur.contract import Part
    from fjotur.front import Pool

    def first(layers):
        return ChunkRef("m", Part(0, layers, reads_tokens=True, gives_scores=False))

    def came(most):
        point = MeetingPoint(SECRET)
        engine = FakeEngine(sizes={first(depth): 10**9 for depth in (20, 12, 8, 6, 4) if depth > most})
        server = AgentServer(DeviceAgent("small", engine, 10**6), SECRET, allowed_weights={"m"}, join=point.address)
        pool = Pool("m", 40, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)
        try:
            pool.add("small", point.agent("small", wait=5))
        finally:
            server.close()
            point.close()
        return pool.probed["small"], {ref.part.last_layer for ref in engine.loads if ref.part.first_layer == 0 and not ref.part.gives_scores}

    said, timed = came(most=6)
    assert timed == {1, 6} and "timed 6 layers deep" in said and "rough" in said
    said, timed = came(most=12)
    assert timed == {1, 12} and "rough" not in said
    with pytest.raises(AgentError, match=r"GiB to hold, .* GiB lent \(timed 4 layers deep, after half the model"):
        came(most=1)


def test_whether_the_model_stands_without_some_of_its_devices_is_weighed_and_nothing_is_changed():
    point = MeetingPoint(SECRET)
    agents = {"a": DeviceAgent("a", FakeEngine(), 1000), "b": DeviceAgent("b", FakeEngine(), 1000), "c": DeviceAgent("c", FakeEngine(), 20)}
    servers = [AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address) for agent in agents.values()]
    from fjotur.front import Pool

    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8)
    try:
        assert all(point.came(name, ARRIVAL) for name in agents)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, list(agents), point.id_of, point.here)
        assert pool.made is not None
        before = {name: list(agent.table) for name, agent in agents.items()}
        assert pool.stands_without(["a"]) is True  # b holds it whole
        assert pool.stands_without(["a", "b"]) is False  # c alone is too small
        assert pool.stands_without(["a", "b", "c"]) is False  # nothing left
        assert pool.stands_without(["elsewhere"]) is None  # not a device here
        assert {name: list(agent.table) for name, agent in agents.items()} == before
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_status_written_while_another_is_being_written_does_not_wait_and_is_written_once_more_after():
    """The pool's status is written by several threads; one of them holds the pool's lock (a device measured while
    the model is not served), and writing takes that lock. Had it waited for the writer that waits for the lock, the
    front would stand still for good: no look again, no device taken, every request waiting."""
    import threading

    from fjotur.front import OneAtATime

    pool_lock, inside, written = threading.Lock(), threading.Event(), []

    def write():
        inside.set()
        with pool_lock:  # as the status takes the pool's lock
            written.append(len(written))

    status = OneAtATime(write)
    with pool_lock:  # the measuring thread holds the pool's lock ...
        other = threading.Thread(target=status)  # ... while a request's coming has the status written
        other.start()
        assert inside.wait(5)
        status()  # the measuring thread says it measures: returns at once instead of waiting
    other.join(5)
    assert not other.is_alive() and written == [0, 1]  # and its write was done after, by the one writing
    status()
    assert written == [0, 1, 2]


def test_a_round_of_looking_that_fails_is_said_and_the_next_is_run_all_the_same(capsys):
    """The meeting point not reached once, as a device was started again, ended the front's looking for good: it went
    on answering, and no device came or went again."""
    import threading

    from fjotur.front import keep_going
    from fjotur.transport import TransportError

    stopping, rounds = threading.Event(), []

    def first():
        rounds.append("first")

    def then():
        rounds.append("then")
        if len(rounds) == 2:
            raise TransportError("cannot reach the meeting point: [SSL: INVALID_ALERT] invalid alert")
        if len(rounds) == 4:
            stopping.set()

    keep_going(stopping, 0.001, first, then, "WATCH")
    assert rounds == ["first", "then", "then", "then"]
    out = capsys.readouterr().out
    assert "WATCH round failed" in out and "INVALID_ALERT" in out and "Traceback" in out


def test_a_round_of_the_watch_is_marked_when_it_ends_even_when_it_fails():
    import threading

    from fjotur.front import keep_going, marked

    marks, calls, stopping = [], [], threading.Event()

    def work():
        calls.append(1)
        if len(calls) == 3:
            stopping.set()  # the third round is the last
        if len(calls) == 2:
            raise RuntimeError("the meeting point not reached once")

    keep_going(stopping, 0, marked(work, lambda: marks.append(1)), marked(work, lambda: marks.append(1)), "WATCH")
    assert len(marks) == 3  # the first round, the one that failed, and the one after it


def test_a_layout_says_what_it_was_predicted_to_take_so_that_it_can_be_held_against_what_is_measured(capsys):
    """What the placement predicted for the layout that stands (a written token, and the request it was weighed by)
    is said when it is laid out and kept in what the pool tells of itself: without it a layout chosen on a wrong
    prediction cannot be told from one that was right. Where not every device's reading was timed the placement
    weighed the request by its writing alone, and that is said: its time is not one for reading the prompt too."""
    from dataclasses import replace

    from fjotur.front import Pool

    there = Devices({"a": 200, "b": 200}, peers=True, probe=2, read_in=2)
    try:
        pool = there.pool
        chosen = pool.made.serving.plan.chosen
        assert chosen.reads and chosen.weighed > 500 * chosen.ms_per_token  # every device's reading was timed, and counted
        assert pool.predicted() == {"ms_per_token": chosen.ms_per_token, "request": {"prompt": 4, "written": 500},
                                    "request_ms": chosen.weighed, "reading_counted": True}
        line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("PREDICTED m: "))
        assert line == pool.said_predicted() == (f"PREDICTED m: a token written in {chosen.ms_per_token:.2f} ms; "
                                                 f"4 positions read and 500 written in {chosen.weighed / 1000:.1f} s")

        key = next(key for key in pool._cap.timings if key[0] == "b")  # one device whose reading was not timed
        timing, source = pool._cap.timings[key]
        pool._cap.timings[key] = (replace(timing, read_ms_per_position=None), source)
        pool.lay_out()
        alone = pool.made.serving.plan.chosen
        assert alone is not chosen and not alone.reads and alone.weighed == pytest.approx(500 * alone.ms_per_token)
        assert pool.predicted() == {"ms_per_token": alone.ms_per_token, "request": {"prompt": 4, "written": 500},
                                    "request_ms": alone.weighed, "reading_counted": False}
        line = [line for line in capsys.readouterr().out.splitlines() if line.startswith("PREDICTED m: ")][-1]
        assert line == pool.said_predicted() and "positions read" not in line
        assert line.endswith(f"; 500 written in {alone.weighed / 1000:.1f} s (reading is not in it: not every device's reading was timed)")

        untimed = replace(pool.made, serving=replace(pool.made.serving, plan=replace(pool.made.serving.plan, chosen=replace(alone, ms_per_token=None))))
        pool.made = untimed  # as a layout of a device nothing was timed on stands
        assert pool.predicted() is None and pool.said_predicted() is None
    finally:
        there.close()
    plain = Devices({"a": 200, "b": 200}, peers=True, probe=2)  # layouts weighed by a written token alone, by no request
    try:
        assert plain.pool.predicted() == {"ms_per_token": plain.pool.made.serving.plan.chosen.ms_per_token}
        assert "written in" in plain.pool.said_predicted() and "500" not in plain.pool.said_predicted().split(" ms")[1]
    finally:
        plain.close()
    nothing = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now")
    assert nothing.predicted() is None and nothing.said_predicted() is None  # nothing laid out


def test_a_device_whose_reading_could_not_be_timed_is_said_with_why_when_it_is_measured(capsys):
    """Every layout with such a device is weighed by writing alone, which may choose one that reads far slower:
    nothing said that it had happened, or why."""
    from fjotur.engine import NoRoom

    class NoRoomToRead(Slow):
        def run(self, ref, job, **kwargs):
            if kwargs.get("tokens") is not None and len(kwargs["tokens"]) > 16:
                raise NoRoom("no room to read so many at once")
            return super().run(ref, job, **kwargs)

    there = Devices({"a": 200, "b": 200}, engine=NoRoomToRead, peers=True, probe=2, read_in=2)
    try:
        pool = there.pool
        timing = next(timing for (name, _), (timing, _) in pool._cap.timings.items() if name == "a")
        assert timing.read_ms_per_position is None and "no room to read so many at once" in timing.read_not_timed
        said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("READ NOT TIMED")]
        assert sorted(line.split(":")[0] for line in said) == ["READ NOT TIMED on a", "READ NOT TIMED on b"]  # once for each
        assert all("no room to read so many at once" in line and "weighed by writing alone" in line for line in said)
        pool._say_read_not_timed("a")  # said once while it stays so
        assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("READ NOT TIMED")]
        # Another device under the name, whose reading was not timed for another reason, is said anew; and what a
        # device says is its own text: it is said in one line, without what would pass for another line of the log.
        from dataclasses import replace

        key = next(key for key in pool._cap.timings if key[0] == "a")
        timing, source = pool._cap.timings[key]
        pool._cap.timings[key] = (replace(timing, read_not_timed="another reason\nREAD NOT TIMED on b: made up\x1b[2J"), source)
        pool._say_read_not_timed("a")
        said = [line for line in capsys.readouterr().out.splitlines() if "READ NOT TIMED" in line]
        assert len(said) == 1 and said[0].startswith("READ NOT TIMED on a: another reason READ NOT TIMED on b: made up") and "\x1b" not in said[0]
        assert pool.predicted()["reading_counted"] is False
    finally:
        there.close()
    timed = Devices({"a": 200, "b": 200}, peers=True, probe=2, read_in=2)
    try:
        assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("READ NOT TIMED")]
        # A device that gives no reason is one from before reasons were said. Such a device turns a piece away where
        # its machine's settings give no context, so what its owner can do about it is said.
        from dataclasses import replace

        key = next(key for key in timed.pool._cap.timings if key[0] == "b")
        timing, source = timed.pool._cap.timings[key]
        timed.pool._cap.timings[key] = (replace(timing, read_ms_per_position=None), source)
        timed.pool._say_read_not_timed("b")
        said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("READ NOT TIMED on b: ")]
        assert len(said) == 1 and "it did not say why" in said[0] and "update" in said[0] and "'context'" in said[0]
        assert "if so" in said[0]  # one cause that leaves no reason, not the only one: it is not said as found
        assert said[0].endswith("; every layout with it is weighed by writing alone")
    finally:
        timed.close()


def test_a_pool_that_keeps_no_conversation_says_what_follows_and_why_not_one():
    """Where not one answered conversation fits beside the model, the pool says what that means to whoever talks to
    it (each turn is read whole again) and why one does not fit: not why four would not, which says nothing of one."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    agent = DeviceAgent("a", FakeEngine(), 500)  # room for the model and a request, not for a conversation besides
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, keep=None)
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.made is not None and pool.kept == 0
        assert pool.kept_why.startswith("no conversation is kept at 8 tokens, so every turn of one is read whole again: 1 would not fit")
        assert "4 kept" not in pool.kept_why and "1 kept" in pool.kept_why  # the reckoning is the one for a single conversation
    finally:
        server.close()
        point.close()


def _keeping(memory, common, rewinds=False, **told):
    """A pool of one device with so much memory, told to keep so many beginnings new conversations share, whose
    model's jobs are taken back to their start only (so that a kept conversation is two jobs' memory, and the
    beginnings are kept at all) unless ``rewinds``."""
    from fjotur.front import Pool

    point, engine = MeetingPoint(SECRET), FakeEngine()
    if not rewinds:
        engine.gives_back = 1
    server = AgentServer(DeviceAgent("a", engine, memory), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, keep_common=common,
                **{"keep": None, **told})
    assert point.came("a", ARRIVAL)
    look = lambda: pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)  # noqa: E731
    look()
    return point, server, pool, look


@pytest.mark.parametrize("memory, common, kept, why", [
    # room for two jobs' memory besides the model's seat: a conversation, and not the two beginnings with it
    (1000, 2, (1, 0), "1 kept without the beginnings new conversations share, so a new conversation is read from its start: with them, 1 would not fit"),
    # for four: one conversation with its beginnings comes before two without
    (1500, 2, (1, 2), "4 would not fit"),
    # for three: one beginning is given up before both are
    (1250, 2, (1, 1), "1 kept with 1 of the beginnings new conversations share: with more, 1 would not fit"),
    (1500, 4, (1, 2), "1 kept with 2 of the beginnings new conversations share: with more, 1 would not fit"),
    (1500, 0, (2, 0), "4 would not fit"),  # told to keep none: nothing to go without, and nothing said of it
    (800, 2, (0, 0), "no conversation is kept at 8 tokens, so every turn of one is read whole again: 1 would not fit"),  # not one, either way
])
def test_where_a_conversation_fits_only_without_the_beginnings_new_ones_share_it_is_kept_without_them(memory, common, kept, why):
    """Kept with the beginnings new conversations share, a conversation took four jobs' memory on a model whose jobs
    are not taken back partway, and where that did not fit beside the model as it is laid out, nothing was kept:
    every turn of a conversation was read whole again. Now the conversations that fit without the beginnings are
    kept: a next turn reads only what is new, a new conversation is read from its start, and the pool says so."""
    point, server, pool, _ = _keeping(memory, common)
    try:
        assert pool.made is not None and (pool.kept, pool.kept_common) == kept, pool.kept_why
        assert pool.kept_why.startswith(why), pool.kept_why
        assert ("without the beginnings" in pool.kept_why) == (kept[0] > 0 and kept[1] == 0 and common > 0)
        assert pool.queue._keep_common == kept[1]  # the line that stands was opened to keep what was weighed
        assert pool.try_contexts((8,))[8]["kept"] == kept[0]  # ... and a context is weighed with it
    finally:
        server.close()
        point.close()


def test_a_model_whose_jobs_are_taken_back_any_number_of_tokens_and_a_pool_told_how_many_to_keep_go_without_nothing():
    """The beginnings are kept only where a job is not taken back partway: on a model where it is, they are no part
    of what a conversation takes, and nothing is tried without them. And a pool told how many conversations to keep
    keeps them as it was told, beginnings and all, or is not served."""
    point, server, pool, _ = _keeping(600, 2, rewinds=True)  # (not one conversation fits: as before)
    try:
        assert (pool.kept, pool.kept_common) == (0, 0) and pool.kept_why.startswith("no conversation is kept at 8 tokens")
    finally:
        server.close()
        point.close()
    point, server, pool, _ = _keeping(1000, 2, keep=1)  # (where one is kept only without them, when it is chosen)
    try:
        assert pool.made is None and "4 kept" in pool.why_not and pool.kept == 0
    finally:
        server.close()
        point.close()


def test_what_a_pool_says_it_keeps_is_what_the_line_that_stands_was_opened_to_keep():
    """A line whose devices and seats have not changed goes on with its jobs through a layout made again, and is
    not opened anew because what would be kept has changed: what the pool says it keeps (conversations, and the
    beginnings new ones share) is what that line keeps, not what a new one would."""
    point, server, pool, _ = _keeping(5000, 2)
    try:
        assert (pool.kept, pool.kept_common) == (4, 2)
        stood = pool.queue
        pool._asked_common = 0  # (as where the same devices would now be weighed to keep the four without them)
        pool.lay_out()
        assert pool.queue is stood and (pool.kept, pool.kept_common) == (4, 2) == (stood._keep, stood._keep_common)
    finally:
        server.close()
        point.close()


@pytest.mark.parametrize("told", [None, 4])
def test_a_pool_not_told_how_many_conversations_to_keep_keeps_as_many_as_fit_beside_the_model(told):
    """Not told, a pool keeps the answered conversations that fit beside the model, up to ``KEEP_MOST``, and never one
    that would cost the model its layout; told, it keeps that many or is not served."""
    from fjotur.front import KEEP_MOST, Pool

    point = MeetingPoint(SECRET)
    agents = {"a": DeviceAgent("a", FakeEngine(), 1000)}  # room for the model and two conversations, not three
    servers = [AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address) for agent in agents.values()]
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, keep=told)
    try:
        assert all(point.came(name, ARRIVAL) for name in agents)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, list(agents), point.id_of, point.here)
        if told is None:
            assert pool.made is not None and pool.kept == 2 < KEEP_MOST
            assert pool.kept_why.startswith(f"{KEEP_MOST} would not fit")
            assert pool.try_contexts((8,))[8]["kept"] == 2
        else:
            assert pool.made is None and "4 kept" in pool.why_not and pool.kept == 0
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_device_lent_in_its_hours_is_left_out_at_its_close_once_no_long_request_needs_it_and_the_rest_serve_less(monkeypatch):
    import fjotur.front as front

    monkeypatch.setattr(front, "CONTEXTS_TRIED", (8, 16, 32, 64))
    point = MeetingPoint(SECRET)
    agents = {"big": DeviceAgent("big", FakeEngine(), 3000), "small": DeviceAgent("small", FakeEngine(), 1000)}
    servers = {name: AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address) for name, agent in agents.items()}
    pool = front.Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=64)
    offered = []
    pool.on_context = lambda: offered.append(pool.offered())

    def look():
        return pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, list(agents), point.id_of, point.here)

    try:
        assert all(point.came(name, ARRIVAL) for name in agents)
        look()
        assert pool.context == 64 and pool.offered() == (64, None)  # "small" alone would hold 16
        hours = {"big": {"hours": "08:00-24:00", "open": True, "closes_at": 1000.0, "opens_at": 30000.0}}
        assert pool.follow_hours(hours, 0, 0.0) == [] and pool.offered() == (64, None)
        # Ten minutes before its close, a new request may fill only what the rest would hold, and is told when more comes back.
        said = pool.follow_hours(hours, 60, 1000.0 - front.HOURS_NOTICE_S)
        assert said == ["HOURS m: a request may fill 16 until its devices open again"]
        assert pool.offered() == (16, (64, 30000.0)) and offered[-1] == pool.offered() and pool.context == 64
        # At its close a request that may still fill 60 is waited for; once none may need more, it is left out.
        assert pool.follow_hours(hours, 60, 1000.0) == [] and pool.leaving == frozenset()
        said = pool.follow_hours(hours, 16, 1001.0)
        assert said[:1] == ["HOURS m: laid out without big"] and said[1].startswith("PLACED 4 layers on small")
        assert pool.context == 16 and pool.offered() == (16, (64, 30000.0))
        # Its host holds it: said closed, and gone. It stays out meanwhile, and more is said to come back when it opens.
        hours = {"big": {"hours": "08:00-24:00", "open": False, "closes_at": None, "opens_at": 30000.0}}
        assert pool.follow_hours(hours, 0, 1100.0) == ["HOURS m: none of its devices closes soon"]
        servers.pop("big").close()
        assert look()[0] == "LEFT big (LineLost)" and pool.offered() == (16, (64, 30000.0))
        # Open again, and back: laid out for the context asked.
        servers["big"] = AgentServer(agents["big"], SECRET, allowed_weights={"m"}, join=point.address)
        assert point.came("big", ARRIVAL)
        look()
        hours = {"big": {"hours": "08:00-24:00", "open": True, "closes_at": 116400.0, "opens_at": 145200.0}}
        said = pool.follow_hours(hours, 0, 30000.0)
        assert "HOURS m: laid out with every device here again" in said and pool.context == 64 and pool.offered() == (64, None)
        # A device that goes away with no hours: the rest serve the longest context they hold, not nothing.
        servers.pop("big").close()
        look()
        assert pool.made is not None and pool.context == 16 and pool.offered() == (16, None) and offered[-1] == (16, None)
    finally:
        for server in servers.values():
            server.close()
        point.close()


class WholeOnly(FakeEngine):
    """An engine that runs a model whole and never a part of it, as one that has a library compute the model does."""

    whole_model_only = chooses_within = True
    most_positions = 4096

    def scored_tokens(self, ref):
        return 64

    def bytes_together(self, refs):
        assert all(ref.part == WHOLE.part for ref in refs), "asked about a part of the model"
        return 300 * len(set(refs))

    def load(self, ref):
        self.bytes_together([ref])
        return super().load(ref)


def whole_pool(engines, **options):
    """A front's pool and devices that come to its meeting point, by name, each with that engine; how to look at them."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    devices = {name: DeviceAgent(name, engine, 1000) for name, engine in engines.items()}
    servers = {name: AgentServer(device, SECRET, allowed_weights={"m"}, join=point.address) for name, device in devices.items()}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", **{"context_tokens": 8, **options})

    def look(*names):
        return pool.look(lambda name: point.agent(name, wait=5) if point.came(name, ARRIVAL) else None, names)

    def close():
        for server in servers.values():
            server.close()
        point.close()

    return pool, devices, look, close


def test_a_device_that_runs_whole_models_only_is_given_the_whole_model_with_nothing_timed():
    pool, devices, look, close = whole_pool({"card": WholeOnly()}, keep=None, batch=True)
    try:
        assert "CAME card" in look("card")
        chosen = pool.made.serving.plan.chosen
        assert chosen.whole and chosen.ms_per_token is None and chosen.stages[0].layers == 4
        assert pool.made.serving.main_seats == 1 and not pool.made.serving.helpers and pool.kept == 0
        assert not pool._cap.timings and not pool._cap.curves and not pool._cap.models
        assert any("no speed is known" in line for line in pool.made.rests_on)
        assert [token for token, _ in pool.queue.submit("job", PROMPT, 5)] == alone(5)
        assert pool.planned_bytes(pool.made) == {"card": 300} == pool.whole_bytes() and pool.scored == 64 and pool.pace_ms() is None
        assert {tokens: said["fits"] for tokens, said in pool.try_contexts((8, 4096, 8192)).items()} == {8192: False}  # whether the others fit is not known
        assert pool.set_context(2048).serving.table["card"][0].room == 2048
        with pytest.raises(Exception, match="4096 positions"):
            pool.set_context(8192)
        assert pool.context == 2048 and pool.queue is not None
        assert not any("CANNOT" in line for line in look("card"))  # and looked at again, it stands
    finally:
        close()


def test_a_device_that_runs_models_whole_is_not_said_to_have_a_reading_that_was_not_timed(capsys):
    """Its layers are not timed at all, since no part of the model runs there: a timing left under its name by a
    device that was there before says nothing of it, and no layout is weighed by it."""
    from fjotur.capability import Source, Timing, model_key

    pool, devices, look, close = whole_pool({"card": WholeOnly()})
    try:
        look("card")
        pool._cap.timings[("card", model_key(pool._ref))] = (Timing(1.0), Source("before"))  # (reading not timed, no reason given)
        capsys.readouterr()
        pool.add("card", pool._agents["card"], pool._ids["card"])
        assert "READ NOT TIMED" not in capsys.readouterr().out
        pool._say_read_not_timed("card")  # (it is what would be said of one that takes layers)
        assert "READ NOT TIMED on card" in capsys.readouterr().out
    finally:
        close()


@pytest.mark.parametrize("first, second", [("card", "other"), ("other", "card")])
def test_a_device_that_runs_whole_models_only_is_never_one_of_several_whichever_comes_first(first, second):
    pool, devices, look, close = whole_pool({"card": WholeOnly(), "other": FakeEngine()})
    try:
        look(first)
        told = " ".join(look(first, second))
        assert f"COULD NOT TAKE {second}" in told and "whole model only" in told and pool.devices() == [first]
        assert [token for token, _ in pool.queue.submit("job", PROMPT, 5)] == alone(5)
        assert not devices[second].table and devices[first].table
    finally:
        close()


@pytest.mark.parametrize("first, second", [("card", "other"), ("other", "card")])
def test_a_device_refused_for_what_the_pool_then_held_is_taken_once_that_has_gone(first, second):
    """Refused beside a device, it is not tried again while that one is here, and is as soon as it is not: still
    connected, and the same process. What was asked to be kept is kept again once the devices allow it."""
    pool, devices, look, close = whole_pool({"card": WholeOnly(), "other": FakeEngine()}, keep=2)
    kept = {"card": 0, "other": 2}
    try:
        happened = look(first)
        assert pool.kept == kept[first], (pool.kept_why, happened)  # what the pool said, should it be otherwise
        assert f"COULD NOT TAKE {second}" in " ".join(look(first, second))
        assert not any(second in line for line in look(first, second)), "tried again though nothing had changed"
        pool.remove(first)
        assert f"CAME {second}" in look(second) and pool.devices() == [second]
        assert pool.kept == kept[second]
        assert [token for token, _ in pool.queue.submit("job", PROMPT, 5)] == alone(5)
        assert f"COULD NOT TAKE {first}" in " ".join(look(first, second))  # and the other way round from here
    finally:
        close()


def test_a_device_that_says_nothing_of_it_is_timed_as_before_and_is_not_asked():
    from fjotur.agent import AgentError

    pool, devices, look, close = whole_pool({"a": FakeEngine()})
    try:
        look("a")
        assert pool.made.serving.plan.chosen.ms_per_token is not None and len(pool._cap.timings) == 1
        with pytest.raises(AgentError, match="timing its layers"):
            devices["a"].told_of(WHOLE)
    finally:
        close()


def test_a_device_in_the_same_process_is_taken_the_same_way_and_one_asked_of_another_model_refuses():
    from fjotur.agent import AgentError

    made, queue = bring_up({"card": DeviceAgent("card", WholeOnly(), 1000)}, "m", 4, [PROMPT] * 2, coordinator="front",
                           rule=HelpTheWaiting(), when="now", context_tokens=8)
    assert made.serving.plan.chosen.ms_per_token is None and [token for token, _ in queue.submit("job", PROMPT, 5)] == alone(5)
    pool, devices, look, close = whole_pool({"card": WholeOnly()})
    try:
        look("card")
        with pytest.raises(AgentError, match="not allowed"):  # only what its owner lets it load, though nothing is loaded for this
            pool._agents["card"].told_of(ChunkRef("another"))
    finally:
        close()


def test_a_whole_model_that_is_larger_than_what_is_lent_is_said_to_be():
    engine = WholeOnly()
    engine.bytes_together = lambda refs: 2000 * len(set(refs))
    pool, devices, look, close = whole_pool({"card": engine})
    try:
        assert "whole or not at all" in " ".join(look("card")) and pool.queue is None
    finally:
        close()


# -- a model laid out for fewer positions than a request was taken for

def shrunk(there, monkeypatch, context):
    """The next layouts of ``there`` are for ``context`` positions, whatever was asked."""
    monkeypatch.setattr(there.pool, "_laid_out_for", lambda agents: there.pool._placement.update(context_tokens=context))


def test_a_request_too_long_for_the_layout_made_since_it_was_taken_is_refused_before_anything_of_it_is_read(monkeypatch):
    """A request's length is looked at once, as it comes in. One that came as the model was being laid out for fewer
    positions was put in all the same, read for as long as there was room (ten minutes, on a real pool), and failed."""
    from fjotur.jobs import TooLongNow

    there = Devices({"a": 1000})
    try:
        shrunk(there, monkeypatch, 5)
        there.pool.lay_out()
        assert there.pool.context == 5
        with pytest.raises(TooLongNow) as told:
            there.pool.submit("long", [1, 2, 3, 4, 5], 2, taken_for=8)
        assert (told.value.tokens, told.value.context, told.value.code) == (5, 5, "too_long")
        assert not any(job == "long" for _, job in there.engines["a"].history)
        # One that leaves room to answer is answered, up to where the positions end, and says it was cut there.
        cut = there.pool.submit("cut", PROMPT, 5, taken_for=8)
        assert [token for token, _ in cut] == expected(2) and cut.most == 2
        whole = there.pool.submit("whole", PROMPT, 2, taken_for=8)
        assert [token for token, _ in whole] == expected(2) and whole.most == 2
    finally:
        there.close()


def test_an_answer_not_carried_on_says_too_how_many_tokens_it_may_write(monkeypatch):
    there = Devices({"a": 1000}, carry_wait=0)  # its caller is given the line's own answer
    try:
        shrunk(there, monkeypatch, 5)
        there.pool.lay_out()
        answer = there.pool.submit("cut", PROMPT, 5, taken_for=8)
        assert [token for token, _ in answer] == expected(2) and answer.most == 2
    finally:
        there.close()


def test_a_request_being_read_is_told_at_once_where_the_layout_that_takes_it_on_is_too_short_for_it(monkeypatch):
    """Its line lost before a word of the answer: it is told it is too long, not tried again until the wait is over."""
    from fjotur.jobs import TooLongNow

    there = Devices({"a": 1000, "b": 1000}, carry_wait=30)
    try:
        answer = there.pool.submit("job", PROMPT, 5)
        shrunk(there, monkeypatch, 3)
        there.servers[there.home()].close()
        began = _time.monotonic()
        with pytest.raises(TooLongNow, match="the prompt is 3 tokens; the model is served for at most 3 now"):
            list(answer)
        assert _time.monotonic() - began < 15 and there.pool.served["failed"] == {"TooLongNow": 1}
    finally:
        there.close()


def test_an_answer_that_fills_the_shorter_layout_that_takes_it_on_ends_there_as_at_its_limit(monkeypatch):
    there = Devices({"a": 1000, "b": 1000}, carry_wait=30)
    try:
        answer, got = there.pool.submit("job", PROMPT, 5), []
        for token, _ in answer:
            got.append(token)
            if len(got) == 2:
                shrunk(there, monkeypatch, 5)
                there.servers[there.home()].close()
        assert got == expected(5)[:len(got)] and 2 <= len(got) < 5 and answer.most == len(got)
        assert there.pool.served["failed"] == {}
    finally:
        there.close()


def _weighing(pool, monkeypatch, layouts, seats=1):
    """The pool's layouts by what they keep: {(conversations, beginnings): (layers on a and b, ms a token, s a first
    reading)}, the rest not fitting. The reading and writing of one request are weighed as placement weighs them."""
    from types import SimpleNamespace as Of

    import fjotur.front as front

    pool._read_in = 512

    def weigh(measured, agents, small, busy, placement, keep=None, common=None, one_device=False):
        found = layouts.get((keep, common) if keep else 0)
        if found is None:
            raise front.NoPlacement("not enough memory")
        layers, ms, reading = found[:3]
        written = pool._request(placement).written
        chosen = Of(ms_per_token=ms, weighed=None if reading is None else reading * 1000 + written * ms)
        return Of(serving=Of(plan=Of(chosen=chosen, line=[(name, n) for name, n in layers.items() if n]), main_seats=found[3] if len(found) > 3 else seats))

    monkeypatch.setattr(pool, "_weigh", weigh)
    monkeypatch.setattr(pool, "_goes_back", lambda keep=None: 0)
    monkeypatch.setattr(front, "line_of", lambda plan: plan.line)
    monkeypatch.setattr(front, "said", lambda made: "+".join(str(n) for _, n in made.serving.plan.line))
    return lambda: pool._keep_for(None, {}, {}, pool._placement)


KEEPS_NONE = ({"a": 22, "b": 18}, 27.2, 107.0)


@pytest.mark.parametrize("layouts, seats, chosen, why", [
    # as reckoned for the mini with the card, 65,536 positions: three states read 18% slower, two 13%
    ({(1, 1): ({"a": 26, "b": 14}, 26.4, 125.9), (1, 0): ({"a": 25, "b": 15}, 26.6, 121.2)}, 1, (1, 0),
     "1 kept with layers moved for it, 25+15 instead of 22+18: a token written takes 0.98 times as long, a new prompt of 32768 read 1.13 times; without the beginnings"),
    ({(1, 1): ({"a": 25, "b": 15}, 26.6, 121.2), (1, 0): ({"a": 24, "b": 16}, 26.8, 116.4)}, 1, (1, 1), "1 kept with layers moved for it, 25+15"),
    ({(1, 0): ({"a": 26, "b": 14}, 26.4, 125.9)}, 1, (0, 2), "no conversation is kept at 65536 tokens, so every turn of one is read whole again: 1 would move layers: 26+14; a token"),
    ({(1, 0): ({"a": 25, "b": 15}, 30.0, 108.0)}, 1, (0, 2), "no conversation is kept"),  # writing a tenth slower is too much
    ({(1, 0): ({"a": 25, "b": 15}, 26.6, None)}, 1, (0, 2), "no conversation is kept"),  # what reading it takes is not known
    ({(1, 0): ({"a": 24, "b": 14, "c": 2}, 26.6, 108.0)}, 1, (0, 2), "no conversation is kept"),  # never another device drawn in
    ({(1, 0): ({"a": 25, "b": 15}, 26.6, 108.0, 3)}, 4, (0, 2), "no conversation is kept"),
    ({(1, 0): ({"a": 25, "b": 15}, 26.6, 108.0)}, 4, (0, 2), "no conversation is kept"),  # with several seats nothing is moved
    ({(1, 2): ({"a": 25, "b": 15}, 26.6, 108.0), (1, 0): KEEPS_NONE}, 1, (1, 0), "1 kept without the beginnings"),  # nothing moved comes first
    ({(2, 0): KEEPS_NONE, (1, 0): KEEPS_NONE, (1, 2): ({"a": 25, "b": 15}, 26.6, 108.0)}, 1, (2, 0), "2 kept without the beginnings"),
])
def test_layers_are_moved_to_keep_a_conversation_only_for_one_seat_and_within_what_it_may_cost(monkeypatch, layouts, seats, chosen, why):
    point, server, pool, _ = _keeping(1000, 2)
    try:
        pool._placement = {**pool._placement, "context_tokens": 65536}
        keep, common, said_why = _weighing(pool, monkeypatch, {0: KEEPS_NONE, **layouts}, seats)()
        assert (keep, common) == chosen and said_why.startswith(why), said_why
    finally:
        server.close()
        point.close()


class Refuses(DeviceAgent):
    """A device that will not take its rows so many times, whatever it said it could hold."""

    def __init__(self, *args, times):
        super().__init__(*args)
        self.times, self.asked = times, 0

    def assign(self, slots):
        if any(not slot.name.startswith("measure-") for slot in slots):  # (what is timed first is another matter)
            self.asked += 1
            if self.asked <= self.times:
                from fjotur.agent import AgentError

                raise AgentError("could not load m: out of memory")
        super().assign(slots)


@pytest.mark.parametrize("times, kept", [(1, 3), (2, 2), (3, 0)])
def test_where_a_device_refuses_what_was_laid_out_to_keep_something_less_is_kept_and_the_model_is_served(times, kept):
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    agent = Refuses("a", FakeEngine(), 10_000, times=times)  # by what it says there is room for four
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, keep=None)
    look = lambda: pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)  # noqa: E731
    try:
        assert point.came("a", ARRIVAL)
        look()
        assert pool.made is not None and pool.kept == kept, (pool.why_not, pool.kept_why)
        assert "refused" in pool.kept_why and pool.context == 8
        tried = agent.asked
        pool._lay_out(pool._serving_agents, "now")
        assert agent.asked == tried and pool.kept == kept  # the same devices are here: not tried again
    finally:
        server.close()
        point.close()


def test_a_device_that_refuses_the_model_with_nothing_kept_as_well_says_nothing_of_keeping():
    from fjotur.front import KEEP_REFUSALS, Pool

    point = MeetingPoint(SECRET)
    agent = Refuses("a", FakeEngine(), 10_000, times=10**6)
    server = AgentServer(agent, SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, keep=None)
    try:
        assert point.came("a", ARRIVAL)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.made is None and "out of memory" in pool.why_not
        assert pool._keep_refused == {} and agent.asked % (KEEP_REFUSALS + 1) == 0
    finally:
        server.close()
        point.close()


# -- what each device did, for the pool's record: the layers it holds times the tokens that went through them


def test_what_each_device_did_is_its_layers_times_the_tokens_read_and_written():
    there = Devices({"a": 1000})
    try:
        written = [token for token, _ in there.pool.submit("one", PROMPT, 6)]
        assert there.pool.did == {"a": 4 * (len(PROMPT) + 6)}
        list(there.pool.submit("two", PROMPT, 6, stop={written[1]}))  # the token it ends on is not one it wrote
        assert there.pool.did == {"a": 4 * (2 * len(PROMPT) + 6 + written.index(written[1]))}
    finally:
        there.close()


def test_what_the_line_remembered_is_not_counted_as_read_again():
    from fjotur.front import Pool

    begun = [*PROMPT] * 100  # long enough to be worth going on from
    point = MeetingPoint(SECRET)
    server = AgentServer(DeviceAgent("a", FakeEngine(), 10_000_000), SECRET, allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [begun] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=600, probe=2, keep=2)
    try:
        assert point.came("a", 5)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 1) else None, sorted(point.waiting()), point.id_of)
        first = [token for token, _ in pool.submit("one", begun, 6)]
        before, turn = pool.did["a"], [*begun, *first, 9]
        answer = pool.submit("two", turn, 4)
        assert len(list(answer)) == 4 and answer.reused > 0
        assert pool.did["a"] - before == 4 * (len(turn) - answer.reused + 4)
    finally:
        server.close()
        point.close()


def test_an_answer_carried_on_or_given_up_counts_for_each_device_what_it_did():
    there = Devices({"a": 1000, "b": 1000})
    try:
        answer, got, first = there.pool.submit("job", PROMPT, 12), [], there.home()
        for token, _ in answer:
            got.append(token)
            if len(got) == 3:
                there.servers[first].close()
        second = there.home()
        assert answer.carries == 1 and set(there.pool.did) == {first, second}
        on_first = there.pool.did[first] // 4 - len(PROMPT)  # written there before it went
        assert 3 <= on_first < 12
        # The other read the prompt and what was written so far, and wrote the rest.
        assert there.pool.did[second] == 4 * (len(PROMPT) + 12)
        before = there.pool.did[second]
        left = there.pool.submit("left", PROMPT, 12)
        next(left)
        next(left)
        left.close()
        left.close()  # closed twice, counted once
        assert there.pool.did[second] - before == 4 * (len(PROMPT) + 2)
    finally:
        there.close()


def test_a_stretch_is_counted_for_whoever_wrote_it():
    from fjotur.front import Stretch

    line = {"a": 3, "b": 1}
    main = Stretch(0)
    main.wrote(False, False)
    main.wrote(False, True)  # the token it ends on
    assert main.did(10, 4, None, line) == {"a": 3 * 7, "b": 7}
    passed_on = Stretch(0)  # the main line began it, and a helper's copy, which holds every layer, was used from there
    for by_helper in (False, True, True):
        passed_on.wrote(by_helper, False)
    assert passed_on.did(10, 0, "h", line) == {"a": 33, "b": 11, "h": 8}
    helped = Stretch(0)
    helped.wrote(True, False)
    assert helped.did(10, 0, "h", line) == {"h": 44}
    reading = Stretch(0)  # it failed, or was given up, while its prompt was read
    assert reading.did(10, 4, None, line) == {}
    reading.read_to = 6
    assert reading.did(10, 4, None, line) == {"a": 6, "b": 2}


def test_an_answer_goes_on_when_what_was_done_for_it_cannot_be_counted(monkeypatch, capsys):
    there = Devices({"a": 1000})
    try:
        monkeypatch.setattr(there.pool, "worked", lambda did: 1 / 0)
        assert [token for token, _ in there.pool.submit("one", PROMPT, 6)] == expected(6)
        assert "not counted: ZeroDivisionError" in capsys.readouterr().out
    finally:
        there.close()


def test_a_model_is_loaded_ahead_only_while_it_is_laid_out_and_nothing_is_moved_for_it():
    """While its owner uses the machine, has paused it, or memory is short, its host takes the unit away: there is
    then nothing to load, and saying that someone is about to ask changes nothing."""
    from fjotur.front import Pool

    point = MeetingPoint(SECRET)
    engine = FakeEngine()
    server = AgentServer(DeviceAgent("a", engine, 1000), SECRET, allowed_weights={"m"}, join=point.address)
    assert point.came("a", ARRIVAL)
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, idle_after=60.0)
    here = [True]

    def present(name):
        return point.agent(name, wait=2) if here[0] and point.came(name, 0.5) else None

    try:
        assert pool.load_ahead() == "cold" and not engine.loaded  # nothing laid out yet
        pool.look(present, "a")
        pool.look(present, "a")
        assert pool.warmth.state == "cold" and not engine.loaded
        here[0] = False
        pool.look(present, "a", here=lambda name: False)  # its host took it away
        assert pool.load_ahead() == "cold" and not engine.loaded
        here[0] = True
        assert until(lambda: pool.look(present, "a") is not None and pool.made is not None and pool.queue is not None)
        assert pool.load_ahead() == "warming"
        assert until(lambda: pool.warmth.state == "warm") and engine.loaded and pool.load_ahead() == "warm"
    finally:
        server.close()
        point.close()
