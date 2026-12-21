"""A placement put into effect: devices get their rows, and a queue runs on them."""

import time

import pytest
from fake_engine import FakeEngine, Stepped

from fjotur.agent import DeviceAgent
from fjotur.assemble import NotAssembled, open_queue
from fjotur.contract import ChunkRef
from fjotur.coordinate import generate
from fjotur.dispatch import HelpTheWaiting
from fjotur.place import DeviceFacts, Link, ModelFacts, plan_serving

MODEL = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
LINKS = {frozenset(("a", "b")): Link(gbps=10.0, round_trip_ms=0.2)}
PROMPT = [5, 6, 7]


def alone(n=6):
    from fjotur.contract import Slot

    agent = DeviceAgent("ref", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({ChunkRef("m")}))])
    return list(generate([(agent, ChunkRef("m"))], "ref", PROMPT, n))


def test_the_queue_runs_on_the_main_line_and_the_helper_that_placement_named():
    serving = plan_serving(MODEL, [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)], LINKS, "a", min_gain=0.99)
    assert serving.helpers == {"b": 1}
    main_engine = Stepped()
    agents = {"a": DeviceAgent("a", main_engine, 1000), "b": DeviceAgent("b", FakeEngine(), 1000)}
    queue = open_queue(serving, agents, HelpTheWaiting())
    assert {name: agent.table for name, agent in agents.items()} == serving.table
    first = queue.submit("one", PROMPT, 6)
    second = queue.submit("two", PROMPT, 6)  # the main line is held, so the helper answers this one
    assert list(second) == [(token, True) for token in alone()]
    main_engine.let(100)
    assert list(first) == [(token, False) for token in alone()]


def test_a_line_cut_over_two_devices_runs_too():
    serving = plan_serving(MODEL, [DeviceFacts("a", 25 / 0.9, 1.0), DeviceFacts("b", 25 / 0.9, 2.0)], LINKS, "a")
    assert len(serving.plan.chosen.stages) == 2
    agents = {name: DeviceAgent(name, FakeEngine(), 1000) for name in "ab"}
    queue = open_queue(serving, agents, HelpTheWaiting())
    assert [token for token, _ in queue.submit("job", PROMPT, 6)] == alone()


def test_a_device_nobody_gave_an_agent_for_is_refused_before_anything_is_assigned():
    serving = plan_serving(MODEL, [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)], LINKS, "a", min_gain=0.99)
    only = {"a": DeviceAgent("a", FakeEngine(), 1000)}
    with pytest.raises(NotAssembled, match="b"):
        open_queue(serving, only, HelpTheWaiting())
    assert only["a"].table == ()


def test_seats_and_batching_reach_the_engine_the_way_placement_wrote_them():
    facts = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    serving = plan_serving(MODEL, facts, LINKS, "a", main_seats=2, batch=True, min_gain=0.99)
    engines = {"a": FakeEngine(), "b": FakeEngine()}
    agents = {name: DeviceAgent(name, engine, 1000) for name, engine in engines.items()}
    queue = open_queue(serving, agents, HelpTheWaiting())
    answers = [queue.submit(name, PROMPT, 6) for name in ("one", "two")]
    assert all([token for token, _ in answer] == alone() for answer in answers)
    assert engines["a"].shared == {"one": True, "two": True}


# -- a smaller model guessing ahead

from dataclasses import replace  # noqa: E402

from fjotur.dispatch import GuessCosts, GuessForBatch  # noqa: E402

GUESSER = ModelFacts("small", 2, layer_bytes=5, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
PAYS = GuessCosts(write_ms=40.0, pass_ms={2: 50.0}, guess_ms=6.0, accept=0.7)


class Off(FakeEngine):
    """Whatever this engine holds as the guesser never agrees with the main model."""

    def run(self, ref, job, **kwargs):
        out = super().run(ref, job, **kwargs)
        return replace(out, tokens=tuple(t + 1 for t in out.tokens)) if ref.weights == "small" else out


def guessing_queue(engine):
    facts = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    serving = plan_serving(MODEL, facts, LINKS, "a", min_gain=0.99, guesser=GUESSER)
    agents = {"a": DeviceAgent("a", engine, 1000), "b": DeviceAgent("b", FakeEngine(), 1000)}
    return serving, agents, open_queue(serving, agents, GuessForBatch(HelpTheWaiting(), PAYS))


def passes_on(engine, weights):
    return sum(1 for ref, _ in engine.history if ref.weights == weights)


def test_placement_gives_the_guesser_a_slot_of_its_own_beside_the_main_line_only_in_the_layout_that_was_measured():
    facts = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    serving = plan_serving(MODEL, facts, LINKS, "a", min_gain=0.99, guesser=GUESSER)
    assert serving.guesser == ("a", ChunkRef("small")) and [slot.name for slot in serving.table["a"]] == ["m", "small (guesses)"]
    assert plan_serving(MODEL, facts, LINKS, "a", min_gain=0.99, guesser=GUESSER, main_seats=2).guesser is None
    tight = [DeviceFacts("a", 45 / 0.9, 1.0), DeviceFacts("b", 1000, 3.0)]  # room for the model, not for both
    assert plan_serving(MODEL, tight, LINKS, "a", min_gain=0.99, guesser=GUESSER).guesser is None
    cut = [DeviceFacts("a", 25 / 0.9, 1.0), DeviceFacts("b", 25 / 0.9, 2.0)]
    assert plan_serving(MODEL, cut, LINKS, "a", guesser=GUESSER).guesser is None


def test_a_batch_job_is_written_with_guesses_and_an_interactive_one_is_not():
    engine = FakeEngine()
    serving, agents, queue = guessing_queue(engine)
    assert [token for token, _ in queue.submit("plain", PROMPT, 6)] == alone()
    assert agents["a"].idle("plain") and not any(ref.weights == "small" for ref, _ in engine.history)
    used = engine.steps
    answer = queue.submit("fast", PROMPT, 6, kind="batch")
    assert [(token, by_helper) for token, by_helper in answer] == [(token, False) for token in alone()]
    assert agents["a"].idle("fast")
    # The fake guesser is the same fake model, so every guess is kept: fewer passes of the main model than tokens.
    assert engine.steps - used < 2 * 6
    assert not any(job == "fast" for _, job in engine.history)  # forgotten on the main chunk and on the guesser's


def test_a_guesser_that_is_never_right_changes_nothing_but_the_work_done():
    engine = Off()
    serving, agents, queue = guessing_queue(engine)
    assert [token for token, _ in queue.submit("fast", PROMPT, 30, kind="batch")] == alone(30)
    assert agents["a"].idle("fast") and not engine.history


def test_a_reader_who_walks_away_from_a_guessed_job_leaves_nothing_on_either_chunk():
    engine = Stepped()
    serving, agents, queue = guessing_queue(engine)
    answer = queue.submit("fast", PROMPT, 40, kind="batch")
    engine.let(7)
    next(iter(answer))
    answer.close()
    engine.let(1000)
    assert agents["a"].idle("fast", timeout=10)
    deadline = __import__("time").time() + 5
    while engine.history and __import__("time").time() < deadline:
        pass
    assert not engine.history and not agents["a"].live()["running"]
    assert [token for token, _ in queue.submit("fast", PROMPT, 6, kind="batch")] == alone()  # the name is free again


def test_the_kind_given_at_the_entry_is_what_decides_whether_a_request_is_guessed_for():
    from fjotur.entry import Entry, Model

    class Letters:
        end_tokens = frozenset()

        def encode(self, prompt):
            return [ord(c) for c in prompt]

        def decode(self, tokens):
            return "".join(chr(ord("a") + token % 26) for token in tokens)

    engine = FakeEngine()
    serving, agents, queue = guessing_queue(engine)
    ids, ticks = iter(range(100)), iter(range(10**6))
    entry = Entry({"m": Model(queue, Letters(), 2048)}, lambda: f"job-{next(ids)}", lambda: float(next(ticks)))
    asked_small = []
    real_run = engine.run

    def watching(ref, job, **kwargs):
        if ref.weights == "small":
            asked_small.append(job)
        return real_run(ref, job, **kwargs)

    engine.run = watching
    plain = "".join(entry.submit("m", "hello", kind="interactive", equivalence="distribution", max_tokens=6))
    assert asked_small == []
    guessed = "".join(entry.submit("m", "hello", kind="batch", equivalence="distribution", max_tokens=6))
    assert asked_small and set(asked_small) == {"job-1"} and guessed == plain


def test_a_rule_that_asks_for_guesses_where_no_guesser_was_placed_gets_plain_writing():
    facts = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    serving = plan_serving(MODEL, facts, LINKS, "a", min_gain=0.99)  # no guesser
    engine = FakeEngine()
    agents = {"a": DeviceAgent("a", engine, 1000), "b": DeviceAgent("b", FakeEngine(), 1000)}
    queue = open_queue(serving, agents, GuessForBatch(HelpTheWaiting(), PAYS))
    assert [token for token, _ in queue.submit("job", PROMPT, 6, kind="batch")] == alone()
    assert engine.steps == 6  # one pass of the main model per token, as without the rule


def test_seats_that_do_not_share_passes_reach_the_devices_as_a_slot_each():
    facts = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    serving = plan_serving(MODEL, facts, LINKS, "a", main_seats=2, min_gain=0.99)
    engine = Stepped()
    agents = {"a": DeviceAgent("a", engine, 1000), "b": DeviceAgent("b", Stepped(), 1000)}
    queue = open_queue(serving, agents, HelpTheWaiting())
    answers = [queue.submit(name, PROMPT, 6) for name in ("one", "two", "three")]
    # Until the engine has been given both, which is what is asked of it: a device counts a job as running a moment
    # before it hands the job to its engine, so the count of two says nothing of the engine yet.
    deadline = time.monotonic() + 5
    while not {"one", "two"} <= set(engine.started_in) and time.monotonic() < deadline:
        time.sleep(0.001)
    assert {engine.started_in.get("one"), engine.started_in.get("two")} == {"m #1", "m #2"}
    assert queue.waiting() == ["three"]  # two seats, two slots; the third waits (the helper copies it)
    engine.let(1000)
    agents["b"].__dict__["_engine"].let(1000)
    assert all([token for token, _ in answer] == alone() for answer in answers)


def test_a_guesser_on_a_device_of_the_line_is_stopped_and_set_right_without_failing_the_job_it_guesses_for():
    """A line over two devices, the guesser on the first of them: it writes ahead under the job's own name while
    the line checks its guesses, and each time it has gone wrong it is stopped and set right, from another thread
    and, in a pool, over the network. Such a stop reached the device while a pass of the model's chunk had come
    and was asking where the job stood, and that pass took it for its own: the job failed as stopped."""
    from fjotur.contract import Part, Slot
    from fjotur.jobs import JobQueue

    front, back, small = ChunkRef("m", Part(0, 2, True, False)), ChunkRef("m", Part(2, None, False, True)), ChunkRef("small")

    class AtWork(Off):  # its guesses never hold; and asked where a job stands on the model's chunk, it takes a moment
        def tokens_read(self, ref, job):
            if ref.weights == "m":
                time.sleep(0.02)
            return super().tokens_read(ref, job)

    class Far(DeviceAgent):  # a stop of the guesser comes a moment after it was sent, as one that crosses a network
        def stop(self, job, ref=None):
            if ref == small:
                time.sleep(0.005)
            return super().stop(job, ref)

    first, second = Far("a", AtWork(), 1000), DeviceAgent("b", FakeEngine(), 1000)
    first.assign([Slot("0", 1, None, frozenset({front})), Slot("guesses", 1, None, frozenset({small}))])
    second.assign([Slot("0", 1, None, frozenset({back}))])
    queue = JobQueue(GuessForBatch(HelpTheWaiting(), PAYS), [(first, front), (second, back)], 1, guesser=(first, small), guesser_apart=True)
    for round_ in range(4):
        assert [token for token, _ in queue.submit(f"fast-{round_}", PROMPT, 12, kind="batch")] == alone(12)
    assert sum(1 for record in first.settled if record.kind == "generate") > 4  # it was set right again, not only begun


def test_a_guesser_on_a_device_of_its_own_writes_ahead_for_batch_jobs_and_is_never_waited_for():
    from fjotur.contract import Slot
    from fjotur.jobs import JobQueue

    main, apart = DeviceAgent("a", FakeEngine(), 1000), DeviceAgent("g", FakeEngine(), 1000)
    whole, small = ChunkRef("m"), ChunkRef("small")
    main.assign([Slot("0", 1, None, frozenset({whole}))])
    apart.assign([Slot("0", 1, None, frozenset({small}))])
    queue = JobQueue(GuessForBatch(HelpTheWaiting(), PAYS), [(main, whole)], 1, guesser=(apart, small), guesser_apart=True)
    assert [token for token, _ in queue.submit("plain", PROMPT, 6)] == alone()
    assert not apart.settled  # an interactive job is not guessed for
    for round_ in range(4):  # which guesses have arrived when the line looks is up to the threads
        answer = queue.submit(f"fast-{round_}", PROMPT, 12, kind="batch")
        assert [token for token, _ in answer] == alone(12)
        assert main.idle(f"fast-{round_}") and apart.idle(f"fast-{round_}")
    assert any(record.kind == "generate" for record in apart.settled)  # it was set writing, not asked guess by guess
    deadline = time.monotonic() + 5  # the guesser is put away just after the answer has ended
    while apart.live()["job_memory_bytes"].get(small) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not apart.live()["job_memory_bytes"].get(small) and not queue.cleanup_errors


def test_a_guesser_on_its_own_device_that_cannot_be_reached_any_more_does_not_cost_the_main_line_its_seat():
    from fjotur.contract import Slot
    from fjotur.jobs import JobQueue

    main, apart = DeviceAgent("a", FakeEngine(), 1000), DeviceAgent("g", FakeEngine(), 1000)
    whole, small = ChunkRef("m"), ChunkRef("small")
    main.assign([Slot("0", 1, None, frozenset({whole}))])
    apart.assign([Slot("0", 1, None, frozenset({small}))])
    queue = JobQueue(GuessForBatch(HelpTheWaiting(), PAYS), [(main, whole)], 1, guesser=(apart, small), guesser_apart=True)

    def gone(*args, **kwargs):
        raise OSError("the laptop went to sleep")

    apart.stop = apart.drop = apart.idle = apart.generate = gone
    assert [token for token, _ in queue.submit("one", PROMPT, 8, kind="batch")] == alone(8)
    assert [token for token, _ in queue.submit("two", PROMPT, 8, kind="batch")] == alone(8)  # the line still has its seat
    assert [token for token, _ in queue.submit("three", PROMPT, 6)] == alone()
    deadline = time.monotonic() + 5
    while not queue.cleanup_errors and time.monotonic() < deadline:
        time.sleep(0.01)
    assert queue.cleanup_errors  # and that it could not be put away is on record


def test_a_guesser_on_its_own_device_that_is_never_right_is_dropped_and_changes_nothing():
    from fjotur.contract import Slot
    from fjotur.jobs import JobQueue

    main, apart = DeviceAgent("a", FakeEngine(), 1000), DeviceAgent("g", Off(), 1000)
    whole, small = ChunkRef("m"), ChunkRef("small")
    main.assign([Slot("0", 1, None, frozenset({whole}))])
    apart.assign([Slot("0", 1, None, frozenset({small}))])
    queue = JobQueue(GuessForBatch(HelpTheWaiting(), PAYS), [(main, whole)], 1, guesser=(apart, small), guesser_apart=True)
    answer = list(queue.submit("fast", PROMPT, 60, kind="batch"))
    assert [token for token, _ in answer] == alone(60)
    runs = sum(1 for record in apart.settled if record.kind == "generate")
    assert 0 < runs < 30  # set right a few times, then told to stop; not once for each of the sixty tokens


# -- a guesser on another device than the main line's

def test_a_guesser_that_cannot_go_beside_the_main_line_is_put_on_another_device_to_write_ahead():
    from fjotur.dispatch import GuessAheadForBatch

    tight = [DeviceFacts("a", 45 / 0.9, 1.0), DeviceFacts("b", 1000, 3.0)]  # a holds the model and nothing more
    serving = plan_serving(MODEL, tight, LINKS, "a", min_gain=0.99, guesser=GUESSER, guesser_on={"b": GUESSER})
    assert serving.guesser == ("b", ChunkRef("small")) and serving.guesser_apart
    assert [slot.name for slot in serving.table["b"]] == ["m", "small (guesses)"]  # b helps with the model and guesses
    roomy = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    beside = plan_serving(MODEL, roomy, LINKS, "a", min_gain=0.99, guesser=GUESSER, guesser_on={"b": GUESSER})
    assert beside.guesser == ("a", ChunkRef("small")) and not beside.guesser_apart  # beside it when it fits there
    assert plan_serving(MODEL, tight, LINKS, "a", min_gain=0.99, guesser_on={"b": GUESSER}, main_seats=2).guesser is None
    full = [DeviceFacts("a", 45 / 0.9, 1.0), DeviceFacts("b", 45 / 0.9, 3.0)]
    assert plan_serving(MODEL, full, LINKS, "a", min_gain=0.99, guesser_on={"b": GUESSER}).guesser is None  # no room anywhere

    agents = {"a": DeviceAgent("a", FakeEngine(), 1000), "b": DeviceAgent("b", FakeEngine(), 1000)}
    queue = open_queue(serving, agents, GuessAheadForBatch(HelpTheWaiting(), {0: 40.0, 2: 50.0}))
    for round_ in range(3):
        assert [token for token, _ in queue.submit(f"fast-{round_}", PROMPT, 12, kind="batch")] == alone(12)
    # Set writing and left to it, which is the form for a guesser elsewhere; asked guess by guess it would be taking turns.
    assert any(record.kind == "generate" for record in agents["b"].settled)
    assert [token for token, _ in queue.submit("plain", PROMPT, 6)] == alone()


def test_on_a_line_cut_over_two_devices_the_guesser_goes_where_fewer_of_the_layers_are():
    cut = [DeviceFacts("a", 40, 1.0), DeviceFacts("b", 40, 2.0)]  # neither holds the model; each has room left beside its share
    serving = plan_serving(MODEL, cut, LINKS, "a", guesser_on={"a": GUESSER, "b": GUESSER})
    stages = serving.plan.chosen.stages
    assert len(stages) == 2 and serving.guesser_apart
    fewest = min(stages, key=lambda stage: (stage.layers, stage.device)).device
    assert serving.guesser == (fewest, ChunkRef("small")) and serving.table[fewest][-1].name == "small (guesses)"


def test_the_beginnings_new_conversations_share_are_kept_only_where_conversations_are_and_jobs_go_back_a_number():
    serving = plan_serving(MODEL, [DeviceFacts("a", 25 / 0.9, 1.0), DeviceFacts("b", 25 / 0.9, 2.0)], LINKS, "a")

    def common(**options):
        agents = {name: DeviceAgent(name, FakeEngine(), 1000) for name in "ab"}
        return open_queue(serving, agents, HelpTheWaiting(), **options)._keep_common

    assert common(keep=4, goes_back=0, keep_common=2) == 2
    assert common(keep=0, goes_back=0, keep_common=2) == 0  # no conversation kept: nothing in common to keep either
    assert common(keep=4, goes_back=None, keep_common=2) == 0  # a job goes back any number: a kept one serves as it is
