"""Several models over the same devices: each laid out as if alone, on what the ones before it left."""

import threading
import time

import pytest
from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.coordinate import generate
from fjotur.dispatch import HelpTheWaiting
from fjotur.front import Pool, Several
from fjotur.share import Book
from fjotur.transport import AgentServer, MeetingPoint

if not hasattr(__import__("ssl").SSLContext, "set_psk_server_callback"):
    pytest.skip("this Python cannot do pre-shared-key TLS", allow_module_level=True)

SECRET, PROMPT = b"a secret only these tests know", [5, 6, 7]


class Slow(FakeEngine):
    def run(self, *args, **kwargs):
        time.sleep(0.03)
        return super().run(*args, **kwargs)


def alone(weights, n=5, prompt=PROMPT):
    reference, whole = DeviceAgent("ref", FakeEngine(), 1000), ChunkRef(weights)
    reference.assign([Slot("0", 1, None, frozenset({whole}))])
    return list(generate([(reference, whole)], "r", prompt, n))


class Devices:
    def __init__(self, rooms, allowed=None, models=("m", "n"), engine=FakeEngine, **options):
        self.point, self.book = MeetingPoint(SECRET), Book()
        self.allowed = {name: set((allowed or {}).get(name, models)) for name in rooms}
        self.agents = {name: DeviceAgent(name, engine(), room) for name, room in rooms.items()}
        self.servers = {name: AgentServer(agent, SECRET, allowed_weights=self.allowed[name], join=self.point.address)
                        for name, agent in self.agents.items()}
        self.several = Several({model: Pool(model, 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now",
                                            context_tokens=8, book=self.book, **options) for model in models}, self.book)
        self.pools = self.several.pools
        for name in rooms:
            assert self.point.came(name, 5)
        self.first = self.look()

    def look(self, take_new=True):
        return self.several.look(lambda name: self.point.agent(name, wait=2) if self.point.came(name, 0.5) else None,
                                 lambda: [*sorted(self.point.waiting()), *self.several.devices()], self.point.id_of, self.point.here, take_new)

    def line(self, model):
        return [stage.device for stage in self.pools[model].made.serving.plan.chosen.stages]

    def holds(self, name):
        return sorted({ref.weights for slot in self.agents[name].table for ref in slot.chunks})

    def restart(self, name, room=1000):
        self.agents[name] = DeviceAgent(name, FakeEngine(), room)
        self.servers[name] = AgentServer(self.agents[name], SECRET, allowed_weights=self.allowed[name], join=self.point.address)
        assert self.point.came(name, 5)

    def close(self):
        for server in self.servers.values():
            server.close()
        self.point.close()


def test_two_models_are_both_answered_and_a_device_holds_the_rows_of_both():
    there = Devices({"a": 1000, "b": 1000})
    try:
        # Each model takes each device in; each is placed, and the first once more if the second's line took its helper.
        assert sum(line.endswith("CAME a") for line in there.first) == 2 and sum("PLACED" in line for line in there.first) in (2, 3)
        for model in ("m", "n"):
            assert [token for token, _ in there.pools[model].submit(f"job-{model}", PROMPT, 5)] == alone(model)
        # Which device is found faster varies from run to run, so the two may be written on the same device or not;
        # either way each device holds exactly what the two layouts put there (a main line or a helper's copy of each).
        for name in there.agents:
            assert there.holds(name) == sorted(model for model in ("m", "n")
                                               if name in there.line(model) or name in there.pools[model].made.serving.helpers)
        assert {weights for name in there.agents for weights in there.holds(name)} == {"m", "n"}
        # A device on one model's main line is not a helper of the other.
        assert not set(there.pools["n"].made.serving.helpers) & set(there.line("m"))
    finally:
        there.close()


def test_laying_one_model_out_again_leaves_the_other_and_its_answer_under_way_alone():
    there = Devices({"a": 1000, "b": 1000, "only-m": 1000}, allowed={"only-m": {"m"}}, engine=Slow)
    try:
        assert any("COULD NOT TAKE only-m" in line and line.startswith("[n]") for line in there.first)
        assert "only-m" in there.pools["m"].devices() and "only-m" not in there.pools["n"].devices()
        standing, answer = there.pools["n"].queue, there.pools["n"].submit("long", PROMPT, 5)
        got = [next(answer)[0]]
        there.servers["only-m"].close()  # a device that only the other model uses
        time.sleep(0.2)
        layout = there.pools["n"].made.serving.table
        happened = there.look()
        assert any(line.startswith("[m] LEFT only-m") for line in happened) and not any(line.startswith("[n] LEFT") for line in happened)
        got += [token for token, _ in answer]
        assert got == alone("n") and answer.carries == 0  # the answer under way was not disturbed
        # The other model is laid out anew only if the first one's line moved onto one of its helpers; otherwise its queue stands.
        if there.pools["n"].made.serving.table == layout:
            assert there.pools["n"].queue is standing and not any(line.startswith("[n]") for line in happened)
        assert [token for token, _ in there.pools["m"].submit("after", PROMPT, 5)] == alone("m")
        assert all(set(there.holds(name)) <= {"m", "n"} and "n" in there.holds(name) for name in there.line("n"))
    finally:
        there.close()


def test_a_device_on_two_models_lines_goes_silent_and_each_job_is_carried_once():
    """The first model's turn of the look gives the device up, and the other model's job learns of it there and then:
    before its own model has been laid out without the device. It waits for that, and is not put on the lost line again."""
    import threading

    class Gated(Slow):
        """Can be made to hold every pass until let go: a device that is there and does not get on with it."""

        def __init__(self):
            super().__init__()
            self.go = threading.Event()
            self.go.set()
            engines.append(self)

        def run(self, *args, **kwargs):
            self.go.wait(20)
            return super().run(*args, **kwargs)

    for _ in range(8):  # which devices a line takes varies from run to run: until one is on both
        engines: list = []
        there = Devices({name: 300 for name in "abcd"}, engine=Gated, peers=True, probe=2, carry_wait=15.0)
        on_both = sorted(set(there.line("m")) & set(there.line("n")))
        if on_both:
            break
        there.close()
    try:
        assert on_both, (there.line("m"), there.line("n"))
        silent, carried = {on_both[0]}, []
        look = lambda: there.several.look(  # noqa: E731
            lambda name: None, there.several.devices, there.point.id_of, lambda name: name not in silent, take_new=False)
        for pool in there.pools.values():
            lay_out = pool.lay_out
            pool.lay_out = lambda *args, lay_out=lay_out, **kwargs: (time.sleep(0.4), lay_out(*args, **kwargs))[1]  # the layout that follows takes a while
            pool.on_loss = look
            pool.on_carried = lambda job, carries, took, why: carried.append((job, carries))
        answers = {model: there.pools[model].submit(f"job-{model}", PROMPT, 12) for model in ("m", "n")}
        got: dict = {model: [] for model in answers}

        def read(model):
            for token, _ in answers[model]:
                got[model].append(token)
                if model == "m" and len(got[model]) == 3:
                    engines["abcd".index(on_both[0])].go.clear()  # it stops in the middle of a pass
                    threading.Timer(0.3, look).start()  # and a look finds it gone

        readers = [threading.Thread(target=read, args=(model,)) for model in answers]
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join(60)
        assert got == {model: alone(model, 12) for model in answers}
        assert sorted(carried) == [("job-m", 1), ("job-n", 1)] and all(on_both[0] not in there.line(model) for model in answers)
    finally:
        for engine in engines:
            engine.go.set()
        there.close()


def test_a_later_model_gets_what_the_earlier_left_and_says_so_when_that_is_not_enough():
    there = Devices({"a": 400}, peers=False)  # one device with room for one model and what its job remembers, not two
    try:
        assert there.pools["m"].made is not None and there.pools["n"].made is None
        assert any(line.startswith("[n] CANNOT SERVE") and "does not fit" in line for line in there.first)
        assert there.holds("a") == ["m"]  # the model that is not served holds nothing
        there.servers["b"] = None
        there.allowed["b"] = {"m", "n"}
        there.restart("b")  # a device with room comes: the later model goes there
        happened = there.look()
        assert there.pools["n"].made is not None and there.line("n") == ["b"], happened
        for model in ("m", "n"):
            assert [token for token, _ in there.pools[model].submit(f"job-{model}", PROMPT, 5)] == alone(model)
    finally:
        there.servers = {name: server for name, server in there.servers.items() if server is not None}
        there.close()


def test_a_device_that_comes_back_as_a_new_process_gets_both_models_again():
    there = Devices({"a": 1000})
    try:
        assert there.holds("a") == ["m", "n"]
        there.servers["a"].close()
        there.restart("a")
        deadline = time.monotonic() + 5
        while there.point.id_of("a") != there.servers["a"].instance and time.monotonic() < deadline:
            time.sleep(0.05)
        happened = there.look()
        assert sum("LEFT a" in line for line in happened) == 2 and sum("PLACED" in line for line in happened) == 2, happened
        assert there.holds("a") == ["m", "n"]
        for model in ("m", "n"):
            assert [token for token, _ in there.pools[model].submit(f"again-{model}", PROMPT, 5)] == alone(model)
    finally:
        there.close()


def test_every_seat_of_both_models_at_full_context_stays_within_each_devices_memory():
    there = Devices({"a": 700, "b": 700}, engine=Slow)
    try:
        answers = [there.pools[model].submit(f"full-{model}", PROMPT, 5) for model in ("m", "n")]  # 3 read and 5 written: the context
        firsts = [next(answer) for answer in answers]  # both under way at once
        for name, agent in there.agents.items():
            live = agent.live()
            assert live["free_memory_bytes"] >= 0 and not live["waiting_for_memory"] and not live["failed_to_load"], (name, live)
        assert [[firsts[i][0], *(token for token, _ in answers[i])] for i in range(2)] == [alone("m"), alone("n")]
        for name, agent in there.agents.items():
            assert agent.live()["free_memory_bytes"] >= 0
    finally:
        there.close()


def test_devices_reached_directly_are_shared_the_same_way():
    book = Book()
    agents = {name: DeviceAgent(name, FakeEngine(), 1000) for name in "ab"}
    pools = {model: Pool(model, 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, book=book)
             for model in ("m", "n")}
    for model, pool in pools.items():
        for name, agent in agents.items():
            pool.add(name, book.share(name, agent, model))  # a survey through a share leaves the other model's rows alone
    for model, pool in pools.items():
        pool.lay_out()
        assert [token for token, _ in pool.submit(f"job-{model}", PROMPT, 5)] == alone(model)
    assert {ref.weights for agent in agents.values() for slot in agent.table for ref in slot.chunks} == {"m", "n"}
    assert [token for token, _ in pools["m"].submit("still", PROMPT, 5)] == alone("m")


def test_no_device_on_one_models_main_line_helps_or_guesses_for_another_in_either_order():
    for _ in range(4):  # which device is found faster varies; whichever way the lines fall, the rule holds
        there = Devices({"a": 1000, "b": 1000, "c": 1000})
        try:
            for model, other in (("m", "n"), ("n", "m")):
                serving = there.pools[model].made.serving
                assert not set(serving.helpers) & set(there.line(other)), (model, dict(serving.helpers), there.line(other))
                assert [token for token, _ in there.pools[model].submit(f"job-{model}", PROMPT, 5)] == alone(model)
        finally:
            there.close()


def test_a_guesser_for_the_first_model_keeps_off_the_other_models_main_line():
    point, book = MeetingPoint(SECRET), Book()
    agents = {name: DeviceAgent(name, FakeEngine(), 1000) for name in "abc"}
    servers = [AgentServer(agent, SECRET, allowed_weights={"m", "n", "small"}, join=point.address) for agent in agents.values()]
    common = dict(coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, book=book)
    several = Several({"m": Pool("m", 4, [PROMPT] * 2, guesser=("small", 2), **common), "n": Pool("n", 4, [PROMPT] * 2, **common)}, book)
    try:
        for name in agents:
            assert point.came(name, 5)
        several.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None,
                     lambda: [*sorted(point.waiting()), *several.devices()], point.id_of, point.here)
        first, second = several.pools["m"].made.serving, several.pools["n"].made.serving
        assert first.guesser is not None and first.guesser_apart
        line_of_second = [stage.device for stage in second.plan.chosen.stages]
        assert first.guesser[0] not in line_of_second and not set(first.helpers) & set(line_of_second)
        assert [token for token, _ in several.pools["m"].submit("fast", PROMPT, 5, kind="batch")] == alone("m")
        assert [token for token, _ in several.pools["n"].submit("other", PROMPT, 5)] == alone("n")
        held = {name: sorted({ref.weights for slot in agent.table for ref in slot.chunks}) for name, agent in agents.items()}
        assert "small" in held[first.guesser[0]] and {"m", "n"} <= {weights for names in held.values() for weights in names}
    finally:
        for server in servers:
            server.close()
        point.close()


def test_a_model_laid_out_again_where_it_stands_still_finds_its_own_weights_on_a_tight_device():
    there = Devices({"a": 640}, peers=False)  # through the meeting point: room for both models and little more
    try:
        assert there.pools["m"].made is not None and there.pools["n"].made is not None, there.first
        for _ in range(2):  # what is loaded comes back over the connection; each model must know its own chunks among it
            for model in ("m", "n"):
                assert there.pools[model].again() == [] and there.pools[model].made is not None
        for model in ("m", "n"):
            assert [token for token, _ in there.pools[model].submit(f"job-{model}", PROMPT, 5)] == alone(model)
    finally:
        there.close()


def test_a_device_given_up_that_comes_back_as_the_same_process_is_not_left_holding_rows_nobody_counts():
    there = Devices({"a": 322}, models=("m",), peers=False)  # just room for the model: 320 is the least it fits in
    try:
        assert there.line("m") == ["a"] and there.holds("a") == ["m"]
        gone = there.several.look(lambda name: None, lambda: [], there.point.id_of, lambda name: False)  # it does not answer: frozen, say
        assert any("LEFT a" in line for line in gone) and there.several.devices() == []
        assert there.holds("a") == ["m"]  # the same process: it still holds what it was given
        back = there.look()
        # What it held was nobody's any more and counted as room that was not there; the model did not fit again.
        assert any(line.endswith("CAME a") for line in back) and any("PLACED" in line for line in back), back
        assert there.line("m") == ["a"] and there.holds("a") == ["m"]
        assert list(generate_for(there, "m")) == alone("m")
    finally:
        there.close()


def generate_for(there, model):
    return [token for token, _ in there.pools[model].submit("again", PROMPT, 5)]


def test_a_device_shared_by_two_models_gives_each_only_what_its_own_room_leaves_after_the_other():
    book = Book()
    engine = FakeEngine({ChunkRef("a"): 30, ChunkRef("b"): 20})
    agent = DeviceAgent("card", engine, 1000)
    first, second = book.share("card", agent, "a"), book.share("card", agent, "b")
    first.assign([Slot("a0", 1, None, frozenset({ChunkRef("a")}))])
    book.laid_out("a", {"card": 30}, ["card"])
    book.laid_out("b", {"card": 50}, ["card"])  # b's layout counts on 50 here, none of it loaded yet
    engine.room = 100  # what the card holds at all, whatever is lent
    # a's own room: the card's 100 less what b counts on (50, none of it loaded)
    assert first.live()["device_room_bytes"] == 100 - 50
    second.assign([Slot("b0", 1, None, frozenset({ChunkRef("b")}))])
    # b's own room: less a's 30 that are loaded, and b's 30 more it counts on beyond its 20 in memory are its own
    assert second.live()["device_room_bytes"] == 100 - 30
    assert first.live()["device_room_bytes"] == 100 - 20 - 30  # b's 20 in memory and the 30 more it counts on
    # A device that says what its room is made of: what the other model holds or counts on is a part of this one's
    # figure too, and is named, or the figure fell as the other warmed with none of the named parts grown.
    assert first.live()["device_room_parts"] is None  # (this one does not say)
    engine.room_parts = lambda: {"card": 164, "others": 0, "others_first": 0, "passes": 64, "beside": 0}
    assert first.live()["device_room_parts"] == {"card": 164, "others": 0, "others_first": 0, "passes": 64, "beside": 0, "other_models": 20 + 30}
    assert second.live()["device_room_parts"]["other_models"] == 30
    engine.room = None
    assert first.live()["device_room_bytes"] is None


class GivenSlowly:
    """A device that answers a table only when let (as one loading a large model), and says whether two tables
    were ever on their way to it at once."""

    def __init__(self, fails_with=None, at_assign=None):
        self.began, self.go, self.given, self.inside, self.together = threading.Event(), threading.Event(), [], 0, False
        self._fails_with, self._at_assign, self._lock = fails_with, at_assign, threading.Lock()

    def assign(self, table):
        with self._lock:
            self.inside += 1
            self.together = self.together or self.inside > 1
        try:
            self.began.set()
            if self._at_assign is not None:
                self._at_assign()
            assert self.go.wait(10)
            if self._fails_with is not None:
                raise self._fails_with
            self.given.append([sorted(ref.weights for ref in slot.chunks) for slot in table])
        finally:
            with self._lock:
                self.inside -= 1

    def live(self):
        return {"loaded": {}, "free_memory_bytes": 1000, "device_room_bytes": None}


def row(weights):
    return Slot("0", 1, None, frozenset({ChunkRef(weights)}))


def test_what_is_recorded_of_the_devices_is_read_while_one_of_them_is_being_given_its_table():
    """Giving a device its table can mean loading a large model, and the device may never answer (it ended, and
    the way to it did not say so): up to half an hour. What every model's layout reads of every device (its rows,
    its room) was held for as long, behind the one lock: the front looked at no device meanwhile, so one that
    left was not seen to leave."""
    book, slow, other = Book(), GivenSlowly(), GivenSlowly()
    giving = threading.Thread(target=lambda: book.share("a", slow, "m").assign([row("m")]), daemon=True)
    giving.start()
    assert slow.began.wait(5)
    read = []

    def reads():
        read.append(book.share("b", other, "m").live()["free_memory_bytes"])
        read.append(book.share("a", slow, "n").live()["free_memory_bytes"])
        read.append(book.rows("a", "m"))
        book.forget("c")
        read.append("all")

    reading = threading.Thread(target=reads, daemon=True)
    reading.start()
    reading.join(2)
    waited = reading.is_alive()
    slow.go.set()
    giving.join(5)
    reading.join(5)
    assert not waited and read == [1000, 1000, (row("m"),), "all"]
    assert slow.given == [[["m"]]]


def test_two_models_given_rows_of_one_device_at_once_reach_it_one_after_the_other_and_the_later_table_has_both():
    """A change sends the device its whole table. Two at once must not pass each other on the way: the table that
    arrives last would be the one recorded first, without the other model's rows."""
    book, device = Book(), GivenSlowly()
    first = threading.Thread(target=lambda: book.share("a", device, "m").assign([row("m")]), daemon=True)
    first.start()
    assert device.began.wait(5)
    second = threading.Thread(target=lambda: book.share("a", device, "n").assign([row("n")]), daemon=True)
    second.start()
    second.join(0.5)
    assert second.is_alive() and not device.together  # it waits for the first to be answered
    device.go.set()
    first.join(5)
    second.join(5)
    assert not device.together and device.given == [[["m"]], [["m"], ["n"]]]
    assert [sorted(ref.weights for ref in slot.chunks) for slot in book.whole_table("a")] == [["m"], ["n"]]


def test_a_table_a_device_did_not_take_leaves_the_rows_it_had_and_nothing_on_a_device_forgotten_meanwhile():
    from fjotur.jobs import LineLost

    book, device = Book(), GivenSlowly()
    device.go.set()
    book.share("a", device, "m").assign([row("m")])
    device._fails_with = LineLost("a has gone")
    with pytest.raises(LineLost):
        book.share("a", device, "m").assign([row("m"), row("m")])
    assert book.rows("a", "m") == (row("m"),)  # as it was
    device._at_assign = lambda: book.forget("a")  # it is seen to have gone while the table is on its way
    with pytest.raises(LineLost):
        book.share("a", device, "m").assign([row("m"), row("m")])
    assert book.rows("a", "m") == () and book.whole_table("a") == []


def test_a_device_that_comes_back_under_its_name_does_not_wait_for_a_table_still_on_its_way_to_the_one_that_went():
    """A device that went without the way to it saying so leaves a table unanswered for as long as one is waited
    for (half an hour). What comes back under its name is given its table at once, and when the one that went is
    at last given up on, nothing is taken back from what was recorded since."""
    from fjotur.jobs import LineLost

    book, went, back = Book(), GivenSlowly(fails_with=LineLost("a has gone")), GivenSlowly()
    back.go.set()
    failed = []

    def to_the_one_that_went():
        try:
            book.share("a", went, "m").assign([row("m"), row("m")])
        except LineLost as error:
            failed.append(error)

    going = threading.Thread(target=to_the_one_that_went, daemon=True)
    going.start()
    assert went.began.wait(5)
    book.forget("a")  # the front has seen it leave

    def comes_back():
        book.bring_in_line("a", back)
        book.share("a", back, "m").assign([row("m")])

    coming = threading.Thread(target=comes_back, daemon=True)
    coming.start()
    coming.join(2)
    waited = coming.is_alive()
    went.go.set()
    going.join(5)
    coming.join(5)
    assert not waited and failed and back.given == [[], [["m"]]]
    assert book.rows("a", "m") == (row("m"),)


def test_a_change_whose_device_is_forgotten_as_its_turn_comes_takes_a_turn_anew_and_leaves_nothing_it_did_not_send():
    """Between a change's turn coming and its rows being recorded, the device may be forgotten: recorded then, they
    would be rows of what comes back, which a failure of this change no longer takes back."""
    import contextlib

    from fjotur.jobs import LineLost

    class ForgottenAsATurnComes(Book):
        turns = 0

        @contextlib.contextmanager
        def changing(self, name):
            with super().changing(name) as still:
                self.turns += 1
                if self.turns == 1:
                    self.forget(name)
                yield still

    book, device = ForgottenAsATurnComes(), GivenSlowly(fails_with=LineLost("a has gone"))
    device.go.set()
    with pytest.raises(LineLost):
        book.share("a", device, "m").assign([row("m")])
    assert book.turns == 2 and book.rows("a", "m") == ()
