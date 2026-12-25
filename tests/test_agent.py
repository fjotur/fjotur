"""The device agent, on an engine that needs no model."""

import pytest
from fake_engine import FakeEngine

from fjotur.agent import AgentError, DeviceAgent
from fjotur.contract import ChunkRef, Part, Slot
from fjotur.engine import EngineError

WHOLE = ChunkRef("m")
FRONT = ChunkRef("m", Part(0, 2, True, False))
BACK = ChunkRef("m", Part(2, None, False, True))
OTHER = ChunkRef("other")


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        self.now += 1.0
        return self.now


def agent_with(*slots, memory=100, sizes=None):
    engine = FakeEngine(sizes)
    agent = DeviceAgent("x", engine, memory, clock=Clock())
    agent.assign(slots)
    return agent, engine


def one_slot(*refs, seats=2):
    return Slot("0", seats, None, frozenset(refs))


PROMPT = [5, 6, 7]


def test_a_cut_model_answers_like_the_whole_one():
    agent, _ = agent_with(one_slot(WHOLE, FRONT, BACK))
    whole = agent.run("a", WHOLE, "job", tokens=PROMPT)
    hidden = agent.run("b", FRONT, "job", tokens=PROMPT).hidden
    cut = agent.run("c", BACK, "job", hidden=hidden)
    assert cut.tokens == whole.tokens


def test_jobs_do_not_see_each_other():
    agent, _ = agent_with(one_slot(WHOLE))
    alone = agent.run("a", WHOLE, "one", tokens=PROMPT).tokens
    agent.run("b", WHOLE, "two", tokens=[9, 9, 9])
    agent.run("c", WHOLE, "three", tokens=PROMPT[:2])
    assert agent.run("d", WHOLE, "three", tokens=PROMPT[2:]).tokens == alone


def test_rewinding_takes_back_exactly_what_was_read():
    agent, _ = agent_with(one_slot(WHOLE))
    expected = agent.run("a", WHOLE, "ref", tokens=PROMPT + [1]).tokens
    agent.run("b", WHOLE, "job", tokens=PROMPT + [8, 8])
    assert agent.run("c", WHOLE, "job", tokens=[1], rewind=2).tokens == expected
    agent.run("d", WHOLE, "job2", tokens=PROMPT + [8, 8])
    agent.rewind(WHOLE, "job2", 2)
    assert agent.run("e", WHOLE, "job2", tokens=[1]).tokens == expected


def test_checking_guesses_returns_a_choice_at_each_position():
    agent, _ = agent_with(one_slot(WHOLE))
    one_by_one, feed = [], PROMPT
    for i in range(3):
        token = agent.run(f"s{i}", WHOLE, "slow", tokens=feed).tokens[0]
        one_by_one.append(token)
        feed = [token]
    checked = agent.run("v", WHOLE, "fast", tokens=PROMPT + one_by_one[:2], last=3).tokens
    assert list(checked) == one_by_one


def test_a_job_carries_on_elsewhere_from_exported_state():
    here, _ = agent_with(one_slot(WHOLE))
    there, _ = agent_with(one_slot(WHOLE))
    first = here.run("a", WHOLE, "job", tokens=PROMPT).tokens[0]
    there.import_state(WHOLE, "job", here.export_state(WHOLE, "job"))
    assert there.run("b", WHOLE, "job", tokens=[first]).tokens == here.run("c", WHOLE, "job", tokens=[first]).tokens


def test_generating_matches_single_passes_and_can_be_cancelled():
    agent, engine = agent_with(one_slot(WHOLE))
    stream = agent.generate("g", WHOLE, "job", PROMPT, max_tokens=50)
    first = [next(stream), next(stream)]
    agent.cancel("g")
    assert list(stream) == []
    steps_when_cancelled = engine.steps
    assert steps_when_cancelled == 2  # nothing more was computed after the cancel
    agent.cancel("g")  # again, and for a work chunk that has ended: not an error
    agent.cancel("never-existed")
    feed, by_hand = PROMPT, []
    for i in range(2):
        feed = [agent.run(f"s{i}", WHOLE, "other", tokens=feed).tokens[0]]
        by_hand.append(feed[0])
    assert first == by_hand
    assert [(s.chunk_id, s.outcome, s.tokens) for s in agent.settled][0] == ("g", "cancelled", 2)


def test_a_slot_gives_out_only_its_seats():
    agent, _ = agent_with(one_slot(WHOLE, seats=1))
    stream = agent.generate("g", WHOLE, "job", PROMPT, max_tokens=5)
    with pytest.raises(AgentError, match="no free seat"):
        agent.run("r", WHOLE, "other", tokens=PROMPT)
    stream.close()
    assert agent.run("r", WHOLE, "other", tokens=PROMPT).tokens


def test_seats_are_per_slot():
    agent, _ = agent_with(Slot("left", 1, None, frozenset({WHOLE})), Slot("right", 1, None, frozenset({OTHER})))
    stream = agent.generate("g", WHOLE, "job", PROMPT, max_tokens=5)
    assert agent.run("r", OTHER, "job", tokens=PROMPT).tokens
    stream.close()


def test_the_table_must_fit():
    agent, _ = agent_with(memory=15)
    with pytest.raises(AgentError, match="not enough memory on the device"):
        agent.assign([one_slot(WHOLE, OTHER)])
    with pytest.raises(AgentError, match="not enough memory in slot"):
        agent.assign([Slot("0", 1, 5, frozenset({WHOLE}))])
    with pytest.raises(AgentError, match="cannot be in another slot"):
        agent.assign([Slot("a", 2, None, frozenset({WHOLE}), batch=True), Slot("b", 1, None, frozenset({WHOLE}))])


def test_a_chunk_in_use_drains_and_the_next_one_waits_for_its_memory():
    agent, engine = agent_with(one_slot(WHOLE), memory=15)
    stream = agent.generate("g", WHOLE, "job", PROMPT, max_tokens=3)
    agent.assign([one_slot(OTHER)])
    live = agent.live()
    assert live["draining"] == [WHOLE] and live["waiting_for_memory"] == [OTHER]
    with pytest.raises(AgentError, match="being unloaded"):
        agent.run("r", WHOLE, "new", tokens=PROMPT)
    with pytest.raises(AgentError, match="waiting for memory"):
        agent.run("r", OTHER, "new", tokens=PROMPT)
    assert len(list(stream)) == 3  # the work already running finishes
    assert engine.loaded == {OTHER}
    assert agent.run("r", OTHER, "new", tokens=PROMPT).tokens


def test_a_chunk_listed_again_before_it_left_is_not_loaded_again():
    agent, engine = agent_with(one_slot(WHOLE))
    stream = agent.generate("g", WHOLE, "job", PROMPT, max_tokens=3)
    agent.assign([one_slot()])
    agent.assign([one_slot(WHOLE)])
    stream.close()
    assert engine.loads == [WHOLE]


def test_the_same_table_again_changes_nothing():
    agent, engine = agent_with(one_slot(WHOLE))
    agent.assign([one_slot(WHOLE)])
    assert engine.loads == [WHOLE]


def test_free_memory_is_what_the_engine_says_is_left():
    agent, _ = agent_with(one_slot(WHOLE), memory=100, sizes={WHOLE: 37})
    assert agent.live()["free_memory_bytes"] == 63


def test_forgetting_a_job_frees_what_it_took():
    agent, _ = agent_with(one_slot(WHOLE, FRONT))
    agent.run("a", WHOLE, "job", tokens=PROMPT)
    agent.run("b", FRONT, "job", tokens=PROMPT)
    assert agent.live()["job_memory_bytes"] == {WHOLE: {"job": 24}, FRONT: {"job": 24}}
    agent.drop("job")
    assert agent.live()["job_memory_bytes"] == {WHOLE: {}, FRONT: {}}
    fresh = agent.run("c", WHOLE, "job", tokens=PROMPT).tokens
    assert fresh == agent.run("d", WHOLE, "another", tokens=PROMPT).tokens


def test_settlement_and_live_state_use_the_clock_they_were_given():
    agent, _ = agent_with(one_slot(WHOLE))
    agent.run("a", WHOLE, "job", tokens=PROMPT)
    record = agent.settled[0]
    assert (record.started, record.finished, record.outcome, record.kind) == (101.0, 102.0, "done", "run")
    assert agent.live()["measured_at"] == 103.0


def test_an_update_is_not_applied_by_a_copy_that_may_not_write():
    agent, _ = agent_with(one_slot(WHOLE))
    with pytest.raises(AgentError, match="not the writable one"):
        agent.apply_update(WHOLE, [], 0.1)


def test_a_chunk_that_cannot_be_loaded_is_reported_and_does_not_break_other_work():
    class Refuses(FakeEngine):
        def load(self, ref):
            if ref == OTHER:
                raise EngineError("no such weights")
            return super().load(ref)

    engine = Refuses()
    agent = DeviceAgent("x", engine, 15, clock=Clock())
    agent.assign([one_slot(WHOLE)])
    stream = agent.generate("g", WHOLE, "job", PROMPT, max_tokens=2)
    agent.assign([one_slot(OTHER)])  # OTHER waits for WHOLE's memory, so nothing fails yet
    assert len(list(stream)) == 2  # the load fails when this ends, and must not come out here
    assert agent.live()["failed_to_load"] == {OTHER: "no such weights"}
    with pytest.raises(AgentError, match="could not be loaded: no such weights"):
        agent.run("r", OTHER, "job", tokens=PROMPT)
    with pytest.raises(AgentError, match="could not load other: no such weights"):
        agent.assign([one_slot(OTHER)])  # asked for directly, it is raised


def test_a_borrowed_device_reports_its_owner_or_says_it_did_not_check():
    assert agent_with(one_slot(WHOLE))[0].live()["owner"] == {"checked": False}
    borrowed = DeviceAgent("x", FakeEngine(), 100, clock=Clock(), owner_share=lambda: 0.25)
    assert borrowed.live()["owner"] == {"checked": True, "available": 0.25}


@pytest.mark.parametrize("place", ["has come", "has not come"])
def test_a_pass_sent_in_order_that_had_come_but_not_begun_when_its_job_was_stopped_neither_runs_nor_waits(place):
    """A prompt is read in pieces sent one behind the other, each to be read at its place. When one of them fails,
    the job is stopped on every device, and the reader hears of the failure once the pieces still on their way
    have come back. A piece that had reached a device and was still asking where the job stood (the engine was
    busy with the piece before it) was not yet work to be stopped, nor waiting for its place: it went on, was read
    here and handed down the line, and on the device that had refused the piece before it it waited out all the
    time a piece may wait for its place. On a card that had no memory for a long prompt, that was 77 seconds with
    every device idle before the caller was told. It is stopped as the others are: not read, and not left waiting."""
    import threading

    class Busy(FakeEngine):  # asked where a job stands while a pass holds it, it answers once that pass is done
        asked, free = threading.Event(), threading.Event()

        def tokens_read(self, ref, job):
            self.asked.set()
            assert self.free.wait(10)
            return super().tokens_read(ref, job)

    engine = Busy()
    engine.free.set()
    agent = DeviceAgent("x", engine, 100)
    agent.assign([one_slot(WHOLE)])
    agent.run("a", WHOLE, "job", tokens=PROMPT)
    engine.asked.clear()
    engine.free.clear()
    raised = []

    def later():
        try:
            agent.run("b", WHOLE, "job", tokens=[8], at=3 if place == "has come" else 6, wait_for=6)
        except AgentError as error:
            raised.append(str(error))

    piece = threading.Thread(target=later, daemon=True)
    piece.start()
    assert engine.asked.wait(5)
    agent.stop("job")
    engine.free.set()
    piece.join(3)
    assert not piece.is_alive() and raised and "stopped" in raised[0], raised
    assert agent.tokens_read(WHOLE, "job") == 3 and agent.idle("job") and not agent._waiting


@pytest.mark.parametrize("told", ["stopped", "set right", "dropped"])
def test_a_pass_that_has_come_is_not_refused_when_another_chunk_of_its_job_is_stopped_here(told):
    """A job may have two chunks on one device under one name: the model's, and the small model that writes guesses
    ahead for it. The guesser is stopped and set right again and again while the job is written (its guesses went
    wrong, or are worth checking no more), each time by a stop of its own chunk. A pass of the model's chunk that had
    come and was still asking where the job stood took that stop for its own and was refused, and the job failed."""
    import threading

    class Busy(FakeEngine):  # asked where the job stands on the model's chunk, it answers once it is let
        asked, free = threading.Event(), threading.Event()

        def tokens_read(self, ref, job):
            if ref == WHOLE:
                self.asked.set()
                assert self.free.wait(10)
            return super().tokens_read(ref, job)

    engine = Busy()
    engine.free.set()
    agent = DeviceAgent("x", engine, 100)
    agent.assign([one_slot(WHOLE, OTHER, seats=4)])
    agent.run("a", WHOLE, "job", tokens=PROMPT)
    agent.run("g", OTHER, "job", tokens=PROMPT)
    engine.asked.clear()
    engine.free.clear()
    done, raised = [], []

    def later():
        try:
            done.append(agent.run("b", WHOLE, "job", tokens=[8], at=3))
        except AgentError as error:
            raised.append(str(error))

    piece = threading.Thread(target=later, daemon=True)
    piece.start()
    assert engine.asked.wait(5)
    if told == "stopped":
        agent.stop("job", OTHER)
    elif told == "set right":
        assert list(agent.generate("h", OTHER, "job", [9], 1, at=2))
    else:
        agent.drop("job", OTHER)
    engine.free.set()
    piece.join(3)
    assert not piece.is_alive() and done and not raised, raised
    assert agent.tokens_read(WHOLE, "job") == 4 and not agent._waiting
    # Its own chunk's stop it does take, and one of the job with no chunk named, and its own chunk's being dropped.
    for take in (lambda: agent.stop("job", WHOLE), lambda: agent.stop("job"), lambda: agent.drop("job", WHOLE)):
        engine.asked.clear()
        engine.free.clear()
        raised.clear()
        piece = threading.Thread(target=later, daemon=True)  # (sent again it is out of step, were it not stopped first)
        piece.start()
        assert engine.asked.wait(5)
        take()
        engine.free.set()
        piece.join(3)
        assert not piece.is_alive() and len(done) == 1 and raised and "stopped" in raised[0], raised
        assert not agent._waiting


def test_a_pass_that_could_not_be_asked_where_its_job_stands_or_could_not_begin_is_counted_as_come_no_more():
    class Failing(FakeEngine):
        fails = False

        def tokens_read(self, ref, job):
            if self.fails:
                raise EngineError("the engine cannot say")
            return super().tokens_read(ref, job)

    engine = Failing()
    agent = DeviceAgent("x", engine, 100)
    agent.assign([one_slot(WHOLE)])
    agent.run("a", WHOLE, "job", tokens=PROMPT)
    engine.fails = True
    with pytest.raises(EngineError, match="cannot say"):
        agent.run("b", WHOLE, "job", tokens=[8], at=3)
    assert not agent._waiting
    engine.fails = False
    assert agent.run("d", WHOLE, "job", tokens=[8], at=3).read == 4 and not agent._waiting


def test_a_pass_that_has_come_and_cannot_begin_is_counted_as_come_no_more():
    import threading

    from fake_engine import Stepped

    engine = Stepped()
    agent = DeviceAgent("x", engine, 100)
    agent.assign([one_slot(WHOLE)])
    first = threading.Thread(target=lambda: agent.run("a", WHOLE, "one", tokens=PROMPT), daemon=True)
    first.start()
    assert engine.waiting.wait(5)  # work chunk "a" is running: a second of that name comes, is in step, and cannot begin
    with pytest.raises(AgentError, match="already running"):
        agent.run("a", WHOLE, "two", tokens=[8], at=0)
    assert not agent._waiting
    engine.let(2)
    first.join(5)
    assert not first.is_alive() and agent.run("b", WHOLE, "two", tokens=[8], at=0).read == 1 and not agent._waiting


def test_a_job_with_work_running_can_be_told_to_stop_and_be_forgotten():
    agent, engine = agent_with(one_slot(WHOLE))
    stream = agent.generate("g", WHOLE, "job", PROMPT, 10)
    next(stream)
    with pytest.raises(AgentError, match="still has work running"):
        agent.drop("job")  # plainly forgetting it is still refused
    agent.drop("job", stop=True)
    assert agent.live()["running"] and (WHOLE, "job") in engine.history  # nothing is torn out from under the work
    with pytest.raises(AgentError, match="is being forgotten"):
        agent.run("r", WHOLE, "job", tokens=[1])
    assert list(stream) == []  # it stops at the next token
    assert not agent.live()["running"] and (WHOLE, "job") not in engine.history and WHOLE in engine.loaded
    assert agent.settled[-1].outcome == "cancelled"
    agent.drop("job", stop=True)  # telling it again is not an error
    assert agent.run("again", WHOLE, "job", tokens=PROMPT).read == len(PROMPT)  # the name starts afresh



def test_writing_shares_passes_only_in_a_slot_that_batches():
    engine = FakeEngine()
    agent = DeviceAgent("d", engine, 100)
    other = ChunkRef("other")
    agent.assign([Slot("together", 2, None, frozenset({WHOLE}), batch=True), Slot("apart", 2, None, frozenset({other}))])
    list(agent.generate("a", WHOLE, "j1", [1], 2))
    list(agent.generate("b", other, "j2", [1], 2))
    assert engine.shared == {"j1": True, "j2": False}


def test_a_stream_that_is_cancelled_or_closed_tells_the_engine_its_writing_is_over():
    released = []

    class Tracked(FakeEngine):
        def generate(self, ref, job, *args, **kwargs):
            try:
                yield from super().generate(ref, job, *args, **kwargs)
            finally:
                released.append(job)

    agent = DeviceAgent("d", Tracked(), 100)
    agent.assign([Slot("0", 4, None, frozenset({WHOLE}))])
    closed = agent.generate("a", WHOLE, "closed", [1], 9)
    next(closed)
    closed.close()
    cancelled = agent.generate("b", WHOLE, "cancelled", [1], 9)
    next(cancelled)
    agent.cancel("b")
    assert list(cancelled) == []
    assert released == ["closed", "cancelled"]


def test_a_pass_on_a_chunk_that_is_not_here_is_refused_by_the_agent_with_the_reason():
    class Strict(FakeEngine):
        def tokens_read(self, ref, job):
            if ref not in self.loaded:
                raise EngineError("the engine does not hold this chunk")
            return super().tokens_read(ref, job)

    agent = DeviceAgent("d", Strict(), 100)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    with pytest.raises(AgentError, match="not loaded here"):
        agent.run("p", ChunkRef("elsewhere"), "job", tokens=[1])


def test_counting_what_a_pass_read_does_not_cost_a_question_to_the_engine_every_pass():
    asked = []

    class Counting(FakeEngine):
        def tokens_read(self, ref, job):
            asked.append(job)
            return super().tokens_read(ref, job)

    agent = DeviceAgent("d", Counting(), 100)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    for i in range(5):
        agent.run(f"p{i}", WHOLE, "job", tokens=[1, 2] if i == 0 else [3])
    assert len(asked) == 1 and [s.read for s in agent.settled] == [2, 1, 1, 1, 1]
    agent.rewind(WHOLE, "job", 2)  # the position moved by other means: ask again, and count from there
    agent.run("q", WHOLE, "job", tokens=[4, 5, 6])
    agent.run("r", WHOLE, "job", tokens=[7], rewind=1)
    assert len(asked) == 2 and [s.read for s in agent.settled][-2:] == [3, 1]
    agent.drop("job")
    agent.run("s", WHOLE, "job", tokens=[9])
    assert agent.settled[-1].read == 1


def test_the_engine_is_told_that_each_slot_computes_by_itself():
    engine = FakeEngine()
    agent = DeviceAgent("d", engine, 100)
    other = ChunkRef("other")
    agent.assign([Slot("one", 1, None, frozenset({WHOLE})), Slot("two", 1, None, frozenset({other}))])
    assert engine.lanes == {"one": {WHOLE}, "two": {other}}
    agent.assign([Slot("two", 2, None, frozenset({WHOLE, other}))])
    assert engine.lanes == {"two": {WHOLE, other}}


def test_a_chunk_in_two_slots_is_in_memory_once_and_seats_its_jobs_one_slot_each():
    agent, engine = agent_with(memory=10)  # room for the chunk once, not twice
    agent.assign([Slot("a", 1, None, frozenset({WHOLE})), Slot("b", 1, None, frozenset({WHOLE}))])
    assert engine.loads == [WHOLE] and engine.lanes == {"a": {WHOLE}, "b": {WHOLE}}
    first = agent.generate("w1", WHOLE, "j1", [1], 5)
    second = agent.generate("w2", WHOLE, "j2", [1], 5)
    next(first), next(second)
    assert engine.started_in == {"j1": "a", "j2": "b"}
    with pytest.raises(AgentError, match="no free seat"):
        agent.generate("w3", WHOLE, "j3", [1], 5)
    first.close()
    # The seat that came free is slot a's; a job that started in b goes on in b.
    second.close()
    again = agent.generate("w4", WHOLE, "j2", [9], 2)
    next(again)
    assert engine.started_in["j2"] == "b"
    again.close()


def test_a_job_goes_back_to_its_slot_when_it_can_and_to_another_when_it_cannot():
    agent, engine = agent_with()
    agent.assign([Slot("a", 1, None, frozenset({WHOLE})), Slot("b", 2, None, frozenset({WHOLE}))])
    agent.run("p1", WHOLE, "j1", tokens=[1])  # j1 is in a
    agent.run("p2", WHOLE, "j1", tokens=[2])
    assert engine.started_in["j1"] == "a"
    held = agent.generate("w", WHOLE, "j2", [1], 5)  # a is free between j1's passes, so j2 takes it
    next(held)
    agent.run("p3", WHOLE, "j1", tokens=[3])  # a is taken and j1 has nothing running: it moves to b
    assert engine.started_in == {"j1": "b", "j2": "a"}
    # A job with work still running stays where that work is, whatever else is free.
    with pytest.raises(AgentError, match="slot a has no free seat"):
        agent.run("p4", WHOLE, "j2", tokens=[4])
    held.close()


def test_seats_are_still_counted_right_when_slots_are_renamed_or_their_names_reused():
    agent, _ = agent_with(memory=100)
    agent.assign([Slot("0", 4, None, frozenset({WHOLE}))])
    streams = [agent.generate(f"w{i}", WHOLE, f"j{i}", [1], 5) for i in range(3)]
    for stream in streams:
        next(stream)
    # Three jobs are running on the chunk: two slots of one seat cannot hold them, whatever they are called.
    with pytest.raises(AgentError, match="already runs more than that"):
        agent.assign([Slot("a", 1, None, frozenset({WHOLE})), Slot("b", 1, None, frozenset({WHOLE}))])
    # The name "0" goes to another chunk. The running work stays with its own chunk, in the slot that has it now.
    agent.assign([Slot("0", 2, None, frozenset({OTHER})), Slot("1", 3, None, frozenset({WHOLE}))])
    with pytest.raises(AgentError, match="slot 1 has no free seat"):
        agent.generate("w3", WHOLE, "j3", [1], 5)
    list(agent.generate("o1", OTHER, "k1", [1], 2))  # and the slot now called "0" has both its seats
    held = [agent.generate(f"o{i}", OTHER, f"k{i}", [1], 5) for i in (2, 3)]
    for stream in [*streams, *held]:
        stream.close()


def test_writing_can_begin_by_setting_a_job_right_in_the_same_request():
    agent, _ = agent_with(one_slot(WHOLE))
    reference, _ = agent_with(one_slot(WHOLE))
    stream = agent.generate("a", WHOLE, "job", [5, 6, 7], 10)
    first = [next(stream), next(stream), next(stream)]
    # Still writing. "You went wrong after the first token you wrote; the text goes on with 40."
    import threading

    again, stopped, stop = [], threading.Event(), agent.stop

    def stop_and_say(*said):
        stop(*said)
        stopped.set()

    agent.stop = stop_and_say
    setting_right = threading.Thread(target=lambda: again.extend(agent.generate("b", WHOLE, "job", [first[0], 40], 3, at=3)))
    setting_right.start()
    assert stopped.wait(5)  # (the new request stops the old writing from its own thread: its tokens are taken once it has)
    assert list(stream) == []  # whoever was taking the old writing's tokens finds it has been stopped
    setting_right.join(5)
    assert again == list(reference.generate("r", WHOLE, "ref", [5, 6, 7, first[0], 40], 3))
    assert agent.idle("job", WHOLE, 1)
    with pytest.raises(AgentError, match="not the 99"):
        agent.generate("c", WHOLE, "job", [1], 1, at=99)


def test_where_a_devices_jobs_stand_and_sit_is_changed_only_with_its_lock_held():
    """Requests come to a device each on a thread of its own, and a layout that lets a chunk go makes anew, from
    what is there, the tables of where jobs stand and which slot each sits in. An entry taken out of one by a
    thread that does not hold the device's lock can go while the table is walked over (which fails the layout),
    or come back in the table made anew. So every change to them is made with the lock held: when writing
    begins, when a job that was to be forgotten ends its work, and when a job is dropped."""
    agent, _ = agent_with(one_slot(WHOLE))
    loose = []

    class Watched(dict):
        def _seen(self, how):
            if not agent._lock._is_owned():
                loose.append(how)

        def pop(self, *said):
            self._seen(f"pop {said[0][1]}")
            return super().pop(*said)

        def __setitem__(self, key, value):
            self._seen(f"set {key[1]}")
            super().__setitem__(key, value)

        def __delitem__(self, key):
            self._seen(f"del {key[1]}")
            super().__delitem__(key)

    agent._stood, agent._home = Watched(), Watched()
    assert len(list(agent.generate("a", WHOLE, "written", [5, 6, 7], 3))) == 3
    agent.drop("written")
    stream = agent.generate("b", WHOLE, "stopped", [5], 5)
    next(stream)
    agent.drop("stopped", stop=True)  # forgotten when its work ends, on whichever thread ends it
    list(stream)
    assert agent.idle("stopped", WHOLE, 1) and not agent._home and not agent._stood
    assert loose == []


def test_while_a_chunk_loads_whoever_waits_is_told_how_far_it_has_come_and_an_engine_that_does_not_say_is_loaded_the_same():
    import threading

    halfway, go_on = threading.Event(), threading.Event()

    class Telling(FakeEngine):
        def load(self, ref, progress=None):
            progress(5, 10)
            halfway.set()
            go_on.wait(5)
            progress(10, 10)
            return super().load(ref)

    agent = DeviceAgent("x", Telling(), 100, clock=Clock())
    assert agent.loading() is None
    loading = threading.Thread(target=agent.assign, args=([one_slot(WHOLE)],))
    loading.start()
    assert halfway.wait(5)
    assert agent.loading() == {"done": 5, "total": 10}  # answered while the load holds the device
    go_on.set()
    loading.join(5)
    assert agent.loading() is None and agent.table
    quiet = DeviceAgent("y", FakeEngine(), 100, clock=Clock())  # its load takes no progress
    quiet.assign([one_slot(WHOLE)])
    assert quiet.loading() is None and quiet.table


def test_the_device_says_how_much_it_holds_of_its_own_where_its_engine_can_tell():
    agent, engine = agent_with(one_slot(WHOLE), memory=100, sizes={WHOLE: 37})
    assert agent.live()["device_room_bytes"] is None
    engine.room = 80
    assert agent.live()["device_room_bytes"] == 80 and agent.live()["free_memory_bytes"] == 63
    # ... and how much where jobs are to read long texts, for each model its engine has had open: the lengths as names
    assert agent.live()["device_room_by_context"] is None
    engine.rooms_by_length = {"a": {2048: 80, 4096: 61, 8192: 0}, "b": {96: 80}}
    assert agent.live()["device_room_by_context"] == {"a": {"2048": 80, "4096": 61, "8192": 0}, "b": {"96": 80}}


def test_how_long_a_job_may_grow_reaches_the_engine_with_the_rows_that_say_it():
    from dataclasses import replace

    agent, engine = agent_with(replace(one_slot(WHOLE), room=8192))
    assert engine.rooms == {"0": 8192}
    agent.assign([one_slot(WHOLE)])  # a row that says nothing: the engine's own default
    assert engine.rooms == {}


def test_asked_to_write_after_what_is_no_list_of_tokens_the_seat_is_given_back():
    agent, _ = agent_with(one_slot(WHOLE, seats=2))
    for n, tokens in enumerate((1, None, True, 1.5) * 3):  # more often than there are seats
        with pytest.raises(TypeError):
            agent.generate(f"g{n}", WHOLE, "job", tokens, 2)
    assert not agent._working
    for n, most in enumerate((1.5, "2", None, [2]) * 3):  # (nor after how many to write that is no whole number: nothing of the job is read first)
        with pytest.raises(TypeError, match="max_tokens is a whole number"):
            list(agent.generate(f"m{n}", WHOLE, "job", PROMPT, most))
    assert not agent._working and agent.tokens_read(WHOLE, "job") == 0
    assert len(list(agent.generate("g", WHOLE, "job", PROMPT, 2))) == 2
