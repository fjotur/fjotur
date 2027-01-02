"""The next turn of a conversation carries on from what the main line still
remembers of the turn before, and reads only what is new."""

import time

import pytest
from fake_engine import FakeEngine, Stepped

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Part, Sampling, Slot
from fjotur.coordinate import generate, helper_job
from fjotur.dispatch import HelpTheWaiting
from fjotur.engine import CannotTakeBack, EngineError, NoRoom
from fjotur.jobs import JobQueue
from fjotur.starts import TALKING_S

WHOLE = ChunkRef("m")
FRONT, BACK = ChunkRef("m", Part(0, 2, True, False)), ChunkRef("m", Part(2, None, False, True))
FIRST = [5, 6, 7, 8, 9, 10]


def device(name="m", refs=(WHOLE,), engine=None):
    agent = DeviceAgent(name, engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset(refs))])
    return agent


def fresh(tokens, n):
    """What a device that remembers nothing writes for these tokens."""
    return list(generate([(device("ref"), WHOLE)], "ref", tokens, n))


def answer(queue, name, tokens, n=5):
    return [token for token, _ in queue.submit(name, tokens, n)]


def reads(agent):
    """Tokens read by each writing job on a device, by job."""
    return {record.job: record.read for record in agent.settled if record.kind == "generate"}


def second_turn(first_answer, more=(40, 41, 42)):
    return FIRST + first_answer + list(more)


def test_the_next_turn_writes_what_a_fresh_read_writes_and_reads_only_what_is_new():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=2, keep_least=1)
    one = answer(queue, "one", FIRST)
    assert one == fresh(FIRST, 5)
    turn = second_turn(one)
    assert answer(queue, "two", turn) == fresh(turn, 5)
    # The first turn left its prompt and four of its five tokens read; the fifth and the new part are read now.
    assert reads(main) == {"one": len(FIRST), "two": 1 + 3}
    assert queue.began == {"carried on": 1, "read whole": 1, "lost": 0}
    assert set(main.live()["job_memory_bytes"][WHOLE]) == {"two"}  # the first turn's job is gone, the second is kept


def test_without_keeping_every_turn_reads_everything_and_nothing_is_remembered():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1)
    one = answer(queue, "one", FIRST)
    turn = second_turn(one)
    assert answer(queue, "two", turn) == fresh(turn, 5)
    assert reads(main) == {"one": len(FIRST), "two": len(turn)}
    assert not main.live()["job_memory_bytes"].get(WHOLE)


def test_a_conversation_whose_history_was_changed_still_gets_the_answer_of_a_fresh_read():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=2, keep_least=3)
    one = answer(queue, "one", FIRST)
    # The answer was edited after its second token: what was read beyond that is taken back.
    edited = FIRST + one[:2] + [77, 78, 79, 80]
    assert answer(queue, "two", edited) == fresh(edited, 5)
    assert reads(main)["two"] == 4 and queue.began["carried on"] == 1
    # Fewer tokens in common than are worth forking (``keep_least``): everything is read.
    other = FIRST[:2] + list(range(100, 112))
    assert answer(queue, "three", other) == fresh(other, 5)
    assert reads(main)["three"] == len(other) and queue.began["read whole"] == 2


def test_only_so_many_jobs_stay_remembered_and_their_names_come_free_again():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=2, keep_least=1)
    for n in range(4):
        answer(queue, f"job-{n}", [n * 20 + i for i in range(6)])
    assert set(main.live()["job_memory_bytes"][WHOLE]) == {"job-2", "job-3"}
    with pytest.raises(ValueError, match="already in the line"):
        queue.submit("job-3", FIRST, 5)  # still remembered under that name
    assert answer(queue, "job-0", FIRST) == fresh(FIRST, 5)  # forgotten, so the name is free


def test_a_short_side_request_is_not_kept_and_does_not_push_out_a_conversation():
    """A title or a summary asked beside a conversation: shorter than is worth starting from, so never taken up,
    and kept it would let go of the conversation's beginning where the line keeps only so many."""
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=1, keep_least=8)
    one = answer(queue, "one", FIRST)  # 6 read and 4 written back: 10, kept
    answer(queue, "title", [90, 91], n=3)  # 2 and 2: not kept
    assert set(main.live()["job_memory_bytes"][WHOLE]) == {"one"}
    turn = second_turn(one)
    assert answer(queue, "two", turn) == fresh(turn, 5) and reads(main)["two"] == 1 + 3


def test_the_same_request_again_carries_on_and_gives_the_same_answer():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=1, keep_least=1)
    assert answer(queue, "one", FIRST) == answer(queue, "again", FIRST) == fresh(FIRST, 5)
    assert reads(main)["again"] == 1  # all but the last token of the prompt was still there


def test_a_line_cut_over_two_devices_carries_on_too():
    front, back = device("a", [FRONT]), device("b", [BACK])
    queue = JobQueue(HelpTheWaiting(), [(front, FRONT), (back, BACK)], 1, keep=1, keep_least=1)
    one = answer(queue, "one", FIRST)
    turn = second_turn(one)
    assert answer(queue, "two", turn) == fresh(turn, 5)
    assert queue.began["carried on"] == 1
    assert set(front.live()["job_memory_bytes"][FRONT]) == {"two"} == set(back.live()["job_memory_bytes"][BACK])


def test_kept_state_that_a_device_no_longer_has_costs_a_whole_read_and_is_counted():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=1, keep_least=1)
    one = answer(queue, "one", FIRST)
    main.drop("one")  # behind the queue's back, as a reassigned table would
    turn = second_turn(one)
    assert answer(queue, "two", turn) == fresh(turn, 5)
    assert queue.began == {"carried on": 0, "read whole": 2, "lost": 1}
    assert reads(main)["two"] == len(turn)


def test_an_answer_that_was_walked_away_from_is_not_kept():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=1, keep_least=1)
    reply = queue.submit("one", FIRST, 50)
    next(reply)
    reply.close()
    turn = FIRST + [1, 2, 3]
    assert answer(queue, "two", turn) == fresh(turn, 5)
    assert queue.began["carried on"] == 0


def test_a_turn_much_longer_than_what_was_kept_still_carries_on():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=2, keep_least=1)
    one = answer(queue, "one", FIRST)
    # Far more is new than was kept (a long answer written elsewhere, a long new message):
    # all of what was kept is used, so taking it over still saves reading it again.
    turn = FIRST + one + list(range(400, 440))
    assert answer(queue, "two", turn) == fresh(turn, 5)
    assert reads(main)["two"] == 1 + 40 and queue.began["carried on"] == 1


def test_a_short_request_that_only_opens_the_same_way_leaves_a_long_conversation_alone():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=2, keep_least=5)
    opening = [1, 2, 3, 4]  # what every request starts with
    long = opening + list(range(200, 230))
    one = answer(queue, "long", long)
    short = opening + [9, 9]  # shares fewer tokens with the long one than are worth forking
    assert answer(queue, "short", short) == fresh(short, 5)
    assert reads(main)["short"] == len(short)
    turn = long + one + [50, 51]
    assert answer(queue, "long again", turn) == fresh(turn, 5)
    assert reads(main)["long again"] == 1 + 2  # the long conversation's state was still there


def helped(keep=2):
    """A main line and a helper, each computing only when let, with one job
    answered and kept and the main line then held by another job. Whatever
    is submitted next waits, so the helper is given a copy of it."""
    main_engine, helper_engine = Stepped(), Stepped()
    main, helper = device("m", engine=main_engine), device("h", engine=helper_engine)
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, {"h": ([(helper, WHOLE)], 1)}, ask_every=0.05, keep=keep, keep_least=1)
    main_engine.let(5)
    one = answer(queue, "one", FIRST)
    busy = queue.submit("busy", list(range(300, 306)), 5)
    return queue, main, main_engine, helper, helper_engine, one, busy


def until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_with_a_helper_the_main_lines_copy_carries_on_and_the_helper_reads_everything():
    queue, main, main_engine, helper, helper_engine, one, busy = helped()
    turn = second_turn(one)
    two = queue.submit("two", turn, 5)
    until(lambda: helper_engine.waiting.is_set())  # the helper has its copy, and is not let
    main_engine.let(10)
    assert [token for token, _ in busy] and list(two) == [(token, False) for token in fresh(turn, 5)]
    assert reads(main)["two"] == 1 + 3
    assert queue.began == {"carried on": 1, "read whole": 2, "lost": 0}
    # What the main line wrote is kept as after a job it answered alone: the turn after carries on.
    after = turn + fresh(turn, 5) + [50]
    main_engine.let(5)
    assert answer(queue, "three", after) == fresh(after, 5)
    assert reads(main)["three"] == 1 + 1
    helper_engine.let(50)
    until(lambda: not helper.live()["job_memory_bytes"].get(WHOLE))  # the copy that lost is forgotten


def test_the_job_right_behind_one_answered_with_a_copy_finds_what_it_left():
    queue, main, main_engine, helper, helper_engine, one, busy = helped()
    turn = second_turn(one)
    after = turn + fresh(turn, 5) + [50]
    two = queue.submit("two", turn, 5)
    three = queue.submit("three", after, 5)  # starts the moment the seat is passed on
    main_engine.let(15)
    assert [token for token, _ in three] == fresh(after, 5) and [token for token, _ in two] == fresh(turn, 5)
    assert reads(main)["three"] == 1 + 1
    helper_engine.let(50)


def test_after_a_helpers_answer_the_next_turn_reads_that_turn_too():
    queue, main, main_engine, helper, helper_engine, one, busy = helped()
    turn = second_turn(one, more=(40, 41))
    two = queue.submit("two", turn, 5)
    helper_engine.let(5)
    assert list(two) == [(token, True) for token in fresh(turn, 5)]
    assert reads(helper)[helper_job("two")] == len(turn)
    main_engine.let(5)
    assert len(list(busy)) == 5
    # The main line never began the second turn, so what it kept of the first is untouched:
    # the third turn carries on from there, and reads the second turn and its answer as well.
    after = turn + fresh(turn, 5) + [50, 51]
    main_engine.let(5)
    assert answer(queue, "three", after) == fresh(after, 5)
    assert reads(main)["three"] == len(after) - (len(FIRST) + 4)
    assert "two" not in reads(main) and queue.kept_lost_to_helpers == 0


def test_a_copy_overtaken_by_a_helpers_answer_keeps_what_it_had_read():
    queue, main, main_engine, helper, helper_engine, one, busy = helped()
    turn = second_turn(one)
    two = queue.submit("two", turn, 5)
    main_engine.let(5)
    assert len(list(busy)) == 5
    until(lambda: queue.began["carried on"] == 1)  # the main line's copy took the kept state, and is not let
    helper_engine.let(5)
    assert list(two) == [(token, True) for token in fresh(turn, 5)]
    main_engine.let(1)  # the pass the copy was in: it is stopped after it, having read the whole second turn
    until(lambda: not queue.waiting() and "two" not in queue._on_main)
    assert set(main.live()["job_memory_bytes"][WHOLE]) >= {"two"}
    after = turn + fresh(turn, 5) + [50]
    main_engine.let(5)
    assert answer(queue, "three", after) == fresh(after, 5)
    assert reads(main)["three"] == 5 + 1  # the helper's answer and what is new
    assert queue.kept_lost_to_helpers == 0 and queue.cleanup_errors == []


def test_a_cut_line_stopped_halfway_through_a_pass_is_brought_back_to_where_all_of_it_stands():
    front_engine, helper_engine = Stepped(), Stepped()
    front, back = device("a", [FRONT], engine=front_engine), device("b", [BACK])
    helper = device("h", engine=helper_engine)
    queue = JobQueue(
        HelpTheWaiting(), [(front, FRONT), (back, BACK)], 1, {"h": ([(helper, WHOLE)], 1)}, ask_every=0.05, keep=2, keep_least=1
    )
    front_engine.let(5)
    one = answer(queue, "one", FIRST)
    busy = queue.submit("busy", list(range(300, 306)), 5)
    turn = second_turn(one)
    two = queue.submit("two", turn, 5)
    front_engine.let(5)
    assert len(list(busy)) == 5
    until(lambda: queue.began["carried on"] == 1)
    helper_engine.let(5)
    assert list(two) == [(token, True) for token in fresh(turn, 5)]
    front_engine.let(1)  # the front reads the new part; the pass is stopped there and never reaches the back
    until(lambda: "two" not in queue._on_main)
    assert front.tokens_read(FRONT, "two") == back.tokens_read(BACK, "two") == len(FIRST) + 4
    after = turn + fresh(turn, 5) + [50]
    front_engine.let(5)
    assert answer(queue, "three", after) == fresh(after, 5)
    assert queue.kept_lost_to_helpers == 0 and queue.cleanup_errors == []


def test_a_stopped_copy_whose_device_cannot_say_where_it_stands_is_forgotten_and_counted():
    class Mute(Stepped):
        mute = False

        def tokens_read(self, ref, job):
            if self.mute:
                raise EngineError("cannot say")
            return super().tokens_read(ref, job)

    main_engine, helper_engine = Mute(), Stepped()
    main, helper = device("m", engine=main_engine), device("h", engine=helper_engine)
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, {"h": ([(helper, WHOLE)], 1)}, ask_every=0.05, keep=2, keep_least=1)
    main_engine.let(5)
    one = answer(queue, "one", FIRST)
    busy = queue.submit("busy", list(range(300, 306)), 5)
    turn = second_turn(one)
    two = queue.submit("two", turn, 5)
    main_engine.let(5)
    assert len(list(busy)) == 5
    until(lambda: queue.began["carried on"] == 1 and main_engine.waiting.is_set())
    main_engine.mute = True
    helper_engine.let(5)
    assert list(two) == [(token, True) for token in fresh(turn, 5)]
    main_engine.let(1)
    until(lambda: queue.kept_lost_to_helpers == 1)
    main_engine.mute = False
    until(lambda: "two" not in main.live()["job_memory_bytes"].get(WHOLE, {}))
    after = turn + fresh(turn, 5) + [50]
    main_engine.let(5)
    assert answer(queue, "three", after) == fresh(after, 5)
    # What "two" had read is gone, but the first turn is still kept (forking from it left it): only the rest is read.
    assert reads(main)["three"] == len(after) - len(FIRST + one[:-1])


def test_an_answer_with_a_copy_that_was_walked_away_from_is_not_kept():
    queue, main, main_engine, helper, helper_engine, one, busy = helped()
    turn = second_turn(one)
    two = queue.submit("two", turn, 50)
    main_engine.let(7)
    assert len(list(busy)) == 5 and next(two)[1] is False
    two.close()
    main_engine.let(50)
    helper_engine.let(50)
    # The main line's seat comes free only when its device has confirmed that the copy stopped. A job submitted
    # before that would wait, the helper (which may compute now) would be given a copy and could answer it first,
    # and the main line would never have read it.
    until(lambda: queue.free_seats() == 1)
    assert answer(queue, "again", turn) == fresh(turn, 5)
    # The walked-away answer is not kept; the first turn still is, and "again" forks from it.
    assert reads(main)["again"] == len(turn) - len(FIRST + one[:-1]) and queue.began["carried on"] == 2


def test_two_seats_carry_on_two_conversations_at_once():
    import threading

    main = DeviceAgent("m", FakeEngine(), 1000)
    main.assign([Slot("0", 2, None, frozenset({WHOLE}))])
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 2, keep=4, keep_least=1)
    starts = {name: [n * 30 + i for i in range(6)] for n, name in enumerate("abcd")}
    firsts = {name: answer(queue, name, tokens) for name, tokens in starts.items()}
    turns = {name + "2": starts[name] + firsts[name] + [90, 91] for name in starts}
    got = {}

    def ask(name):
        got[name] = answer(queue, name, turns[name])

    threads = [threading.Thread(target=ask, args=(name,)) for name in turns]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert got == {name: fresh(tokens, 5) for name, tokens in turns.items()}
    assert queue.began == {"carried on": 4, "read whole": 4, "lost": 0}
    assert all(reads(main)[name] == 1 + 2 for name in turns)


class Roomy(FakeEngine):
    """Has room to remember ``jobs`` jobs at a time: a pass for one more is refused (``NoRoom``)."""

    def __init__(self, jobs):
        super().__init__()
        self.jobs = jobs

    def run(self, ref, job, **kwargs):
        from fjotur.engine import NoRoom

        held = {j for (r, j), h in self.history.items() if r == ref and h}
        if job not in held and len(held) >= self.jobs:
            raise NoRoom(f"{job}: no room beside {sorted(held)}")
        return super().run(ref, job, **kwargs)


def test_a_job_with_no_room_lets_kept_beginnings_go_the_least_lately_used_first_and_starts_again():
    main = device(engine=Roomy(2))
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=4, keep_least=1)
    answer(queue, "one", FIRST)
    answer(queue, "two", [50, 51, 52, 53])
    assert queue.let_go_for_room == 0
    other = [60, 61, 62, 63, 64]
    assert answer(queue, "three", other) == fresh(other, 5)  # no room beside two kept: "one" goes, the least lately used
    assert queue.let_go_for_room == 1
    assert set(main.live()["job_memory_bytes"][WHOLE]) == {"two", "three"}


def test_with_nothing_kept_to_let_go_a_job_with_no_room_fails_as_before():
    from fjotur.engine import NoRoom

    queue = JobQueue(HelpTheWaiting(), [(device(engine=Roomy(0)), WHOLE)], 1, keep=2, keep_least=1)
    with pytest.raises(NoRoom):
        answer(queue, "one", FIRST)


def test_an_answer_says_how_much_of_its_prompt_was_not_read_again():
    main = device()
    queue = JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, keep=2, keep_least=1)
    first = queue.submit("one", FIRST, 5)
    one = [token for token, _ in first]
    assert first.reused == 0
    second = queue.submit("two", second_turn(one), 5)
    list(second)
    assert second.reused == len(FIRST) + len(one) - 1  # all but the last token written, which was never read


class KeepsAMatrix(FakeEngine):
    """Takes a job back whole or not at all, as an engine does where a layer keeps a matrix."""

    def rewind(self, ref, job, tokens):
        if 0 < tokens < len(self.history.get((ref, job), ())):
            raise CannotTakeBack(f"cannot take back {tokens} of what {job} read")
        super().rewind(ref, job, tokens)

    def fork(self, ref, job, as_job, upto=None):
        if upto is not None and upto != len(self.history.get((ref, job), ())):
            raise CannotTakeBack(f"cannot fork {job} at {upto}: all of it or none")
        super().fork(ref, job, as_job, upto)


def matrix_queue(goes_back):
    engine = KeepsAMatrix()
    return engine, JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=goes_back,
                            keep_common=1)


class KeepsItsLast(FakeEngine):
    """Takes a job back only so many tokens from the furthest it has read, or whole: as an engine does whose layers
    keep the last positions they look at and a few more. A copy counts from where the job it was made of had read."""

    def __init__(self, back):
        super().__init__()
        self.back, self.far, self.forked, self.refused = back, {}, [], []

    def _furthest(self, key):
        self.far[key] = max(self.far.get(key, 0), len(self.history.get(key, ())))
        return self.far[key]

    def _reaches(self, key, keep, asked):
        if keep and self._furthest(key) - keep > self.back:
            self.refused.append(asked)
            raise CannotTakeBack(f"{key[1]} goes back to {self.far[key] - self.back} tokens read at the least, not to {keep}")

    def rewind(self, ref, job, tokens):
        keep = len(self.history.get((ref, job), ())) - tokens
        if tokens > 0:
            self._reaches((ref, job), keep, ("rewind", job, keep))
        super().rewind(ref, job, tokens)
        if keep == 0:
            self.far.pop((ref, job), None)  # the text begins again

    def fork(self, ref, job, as_job, upto=None):
        self.forked.append((job, as_job, upto))
        if upto is not None:
            self._reaches((ref, job), upto, ("fork", job, upto))
        super().fork(ref, job, as_job, upto)
        self.far[(ref, as_job)] = self._furthest((ref, job)) if upto != 0 else 0


def ring_queue(back):
    engine = KeepsItsLast(back)
    return engine, JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=back, keep_common=1)


def turn(queue, name, tokens, n=5):
    answer = queue.submit(name, tokens, n)
    return [item[0] for item in answer if isinstance(item, tuple)], answer.reused  # not how far the prompt was read


def kept_on(engine):
    return sorted(job for (_, job) in engine.history)


def test_where_jobs_cannot_be_taken_back_a_next_turn_that_writes_the_answer_otherwise_carries_on_from_the_prompt():
    engine, queue = matrix_queue(goes_back=0)
    one, _ = turn(queue, "one", FIRST)
    assert one == fresh(FIRST, 5) and kept_on(engine) == ["one", "one@read"]
    trimmed = FIRST + one[1:] + [40, 41]  # the last answer written back otherwise than it was written
    two, reused = turn(queue, "two", trimmed)
    assert two == fresh(trimmed, 5)
    assert reused == len(FIRST) - 1  # from where its prompt had been read, but for its last token
    assert kept_on(engine) == ["two", "two@read"]  # the conversation has moved on: the first turn's are let go


def test_where_jobs_go_back_a_few_tokens_a_next_turn_without_the_prompts_last_ones_carries_on_from_before_them():
    """A chat format that ends a prompt with tokens the next turn's does not have (an empty stretch of thinking it
    writes for the model): the prompt as it was read is taken back over those, which are within what a job at rest
    goes back, and only what follows is read."""
    engine, queue = ring_queue(3)
    prompt = FIRST + [90, 91, 92]
    one, _ = turn(queue, "one", prompt)
    assert one == fresh(prompt, 5) and kept_on(engine) == ["one", "one@read"]
    then = FIRST + one + [40, 41]
    two, reused = turn(queue, "two", then)
    assert two == fresh(then, 5)
    assert reused == len(FIRST)  # from the prompt as read (all but its last token), taken back the two that differ
    assert ("one@read", "two", len(FIRST)) in engine.forked and not engine.refused
    assert kept_on(engine) == ["two", "two@read"]  # the conversation has moved on
    # ... and the answered job itself is within reach where the answer is short enough: a prompt that goes on from it
    longer = then + two[:-2] + [50, 51]  # all the job had read (its answer but the last token) but one
    three, reused = turn(queue, "three", longer)
    assert three == fresh(longer, 5) and reused == len(then) + len(two) - 2


def test_a_next_turn_that_differs_further_back_than_jobs_go_reads_everything_and_asks_for_no_copy():
    engine, queue = ring_queue(3)
    prompt = FIRST + [90, 91, 92, 93, 94]  # the prompt as read ends with four the next does not have: one too many
    one, _ = turn(queue, "one", prompt)
    then = FIRST + one + [40, 41]
    asked = len(engine.forked)
    two, reused = turn(queue, "two", then)
    assert two == fresh(then, 5) and reused == 0
    assert [made for made in engine.forked[asked:] if made[1] == "two"] == [] and not engine.refused


def test_a_kept_job_that_had_been_taken_back_before_is_refused_and_the_turn_reads_everything():
    """How far a job goes back is counted from the furthest it has read, which whoever kept it does not know: where
    that is further than it stands, the device refuses, the turn is answered from the start, and that kept job is
    from then on used only where all of it is shared."""
    engine, queue = ring_queue(3)
    prompt = FIRST + [90, 91, 92]
    turn(queue, "one", prompt)
    engine.far[(WHOLE, "one@read")] += 5  # as if it had read five tokens more and been taken back over them
    then = FIRST + [30, 31, 40, 41]
    two, reused = turn(queue, "two", then)
    assert two == fresh(then, 5) and reused == 0
    assert engine.refused == [("fork", "one@read", len(FIRST))]
    asked = len(engine.forked)
    nearer = FIRST + [90, 77, 78]  # shares the most with the one that was refused: it is not asked again
    again, reused = turn(queue, "three", nearer)
    assert again == fresh(nearer, 5) and len(engine.refused) == 1
    assert [made for made in engine.forked[asked:] if made[0] == "one@read"] == []
    assert reused == len(FIRST)  # (from the second turn's prompt as read, which reaches that far back)


def test_where_the_answer_is_written_back_as_it_was_written_the_next_turn_carries_on_from_all_of_it():
    engine, queue = matrix_queue(goes_back=0)
    one, _ = turn(queue, "one", FIRST)
    whole = FIRST + one + [40, 41]
    two, reused = turn(queue, "two", whole)
    assert two == fresh(whole, 5) and reused == len(FIRST) + len(one) - 1


def test_without_keeping_what_was_read_a_next_turn_that_differs_reads_everything_again():
    engine, queue = matrix_queue(goes_back=None)
    one, _ = turn(queue, "one", FIRST)
    assert kept_on(engine) == ["one"]
    trimmed = FIRST + one[1:] + [40, 41]
    two, reused = turn(queue, "two", trimmed)
    assert two == fresh(trimmed, 5) and reused == 0


def test_over_several_devices_reading_in_pieces_the_prompt_is_kept_as_read_and_the_answer_is_the_same():
    engines = KeepsAMatrix(), KeepsAMatrix()
    line = [(device("a", (FRONT,), engines[0]), FRONT), (device("b", (BACK,), engines[1]), BACK)]
    queue = JobQueue(HelpTheWaiting(), line, 1, keep=4, keep_least=1, goes_back=0, read_in=2)
    prompt = FIRST + [11, 12, 13]
    one, _ = turn(queue, "one", prompt)
    assert one == fresh(prompt, 5)
    assert all(kept_on(engine) == ["one", "one@read"] for engine in engines)
    trimmed = prompt + one[2:] + [40]
    two, reused = turn(queue, "two", trimmed)
    assert two == fresh(trimmed, 5) and reused == len(prompt) - 1


@pytest.mark.parametrize("keeps_read", [False, True])
def test_two_conversations_that_begin_alike_each_carry_on_from_their_own_last_turn(keeps_read):
    engine = KeepsAMatrix() if keeps_read else FakeEngine()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=0 if keeps_read else None)
    shared_start = list(range(100, 140))  # the same long beginning: a system text, the tools
    a1, b1 = shared_start + [1, 2, 3], shared_start + [7, 8, 9]
    a_one, _ = turn(queue, "a1", a1)
    b_one, _ = turn(queue, "b1", b1)
    a2, b2 = a1 + a_one + [4], b1 + b_one + [10]
    assert turn(queue, "a2", a2)[1] == len(a1) + len(a_one) - 1
    assert turn(queue, "b2", b2)[1] == len(b1) + len(b_one) - 1  # the other conversation's turn let none of it go


def test_a_job_carried_on_with_what_it_wrote_keeps_its_prompt_as_read_and_counts_what_it_wrote():
    class Seen(KeepsAMatrix):
        draws_narrowed = True

        def __init__(self):
            super().__init__()
            self.asked = []  # what the line asked of the device: (how, where the job stood, the tokens, the sampling)

        def run(self, ref, job, *, tokens=None, sampling=Sampling(), **kwargs):
            if job == "j+1" and not self.writing:
                self.asked.append(("run", len(self.history.get((ref, job), ())), list(tokens or ()), sampling))
            return super().run(ref, job, tokens=tokens, sampling=sampling, **kwargs)

        def generate(self, ref, job, tokens, max_tokens, sampling=Sampling(), *args, **kwargs):
            self.asked.append(("generate", len(self.history.get((ref, job), ())), list(tokens), sampling))
            self.writing = True
            try:
                yield from super().generate(ref, job, tokens, max_tokens, sampling, *args, **kwargs)
            finally:
                self.writing = False

        writing = False

    engine = Seen()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=0)
    prompt, written = FIRST, [20, 21, 22]
    counting = Sampling(presence=4096, counted_from=len(prompt))
    list(queue.submit("j+1", prompt + written, 3, counting, prompt_ends=len(prompt)))
    assert engine.history[(WHOLE, "j+1@read")] == prompt[:-1]  # kept where the prompt ends, not after what was written
    read, write = engine.asked
    assert read[0] == "run" and read[2] == prompt[:-1] and read[3].counted_from == len(prompt)
    assert write[0] == "generate" and write[1] == len(prompt) - 1 and write[2] == prompt[-1:] + written
    assert write[3] == counting  # what was written is read on with what the penalty counts


def test_a_job_with_no_room_is_not_started_again_and_again_to_keep_its_read_prompt():
    class NoRoomToWrite(KeepsAMatrix):
        def generate(self, *args, **kwargs):
            raise NoRoom("no room to write")

    engine = NoRoomToWrite()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=0)
    with pytest.raises(Exception, match="no room"):
        list(queue.submit("j", FIRST + [11, 12], 3))
    assert queue.let_go_for_room == 1  # its own read prompt, once, and then it said there was no room


def test_the_same_prompt_again_lets_none_of_the_read_prompt_go_and_a_trimmed_next_turn_still_carries_on():
    engine, queue = matrix_queue(goes_back=0)
    one, _ = turn(queue, "one", FIRST)
    again, reused = turn(queue, "again", FIRST)  # asked again: begun from where the prompt was read, no new one kept
    assert again == one and reused == len(FIRST) - 1
    assert "one@read" in kept_on(engine)
    trimmed = FIRST + again[1:] + [40]
    assert turn(queue, "two", trimmed)[1] == len(FIRST) - 1


def test_a_job_started_again_for_room_keeps_its_read_prompt_for_the_next_turn():
    class RoomAtSecondTry(KeepsAMatrix):
        refuse = False

        def generate(self, *args, **kwargs):
            if self.refuse:
                self.refuse = False
                raise NoRoom("no room to write yet")
            yield from super().generate(*args, **kwargs)

    engine = RoomAtSecondTry()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=0)
    turn(queue, "zero", [30, 31, 32, 33, 34])  # another conversation's, kept before: let go first for room
    engine.refuse = True
    one, _ = turn(queue, "one", FIRST)
    assert one == fresh(FIRST, 5) and queue.let_go_for_room == 1
    assert "one@read" in kept_on(engine)  # started again from it, and kept after its answer was
    trimmed = FIRST + one[1:] + [40]
    assert turn(queue, "two", trimmed)[1] == len(FIRST) - 1


OPENING = list(range(100, 140))  # what every new conversation of a caller begins with: a tool's instructions and tools


def new_conversation(n):
    return OPENING + [200 + n, 300 + n, 400 + n]


def test_where_jobs_cannot_be_taken_back_a_new_conversation_is_kept_where_it_parts_from_the_last_and_the_next_begin_there():
    engine, queue = matrix_queue(goes_back=0)
    a, reused = turn(queue, "a", new_conversation(1))
    assert a == fresh(new_conversation(1), 5) and reused == 0 and kept_on(engine) == ["a", "a@read"]
    b, reused = turn(queue, "b", new_conversation(2))  # shares all of nothing kept: read whole, and kept where it parts
    assert b == fresh(new_conversation(2), 5) and reused == 0 and queue.kept_in_common == 1
    assert kept_on(engine) == ["a", "a@read", "b", "b@common", "b@read"]
    assert engine.history[(WHOLE, "b@common")] == OPENING
    for n, name in enumerate(["c", "d", "e"], 3):  # every new conversation after begins from there, and it stays
        written, reused = turn(queue, name, new_conversation(n))
        assert written == fresh(new_conversation(n), 5) and reused == len(OPENING)
        assert "b@common" in kept_on(engine) and queue.kept_in_common == 1  # kept once: they part where it stands
        if name == "c":
            assert {"b", "b@read"} <= set(kept_on(engine))  # the conversation it was kept of is none of c's to let go
    c_again = new_conversation(3) + fresh(new_conversation(3), 5) + [41]
    assert turn(queue, "c2", c_again)[1] == len(c_again) - 2  # a next turn still carries on from its own turn before
    assert "b@common" in kept_on(engine)
    assert turn(queue, "f", new_conversation(9))[1] == len(OPENING)


def test_a_conversation_summed_up_by_another_goes_on_from_its_instructions_though_nothing_else_of_it_is_kept():
    """As OpenCode 1.19.6 does on a line that keeps one conversation: the summary is asked for as a conversation with other
    instructions and no tools, and takes the one's place; then the first goes on, summed up, under its own again."""
    engine = KeepsAMatrix()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=1, keep_least=1, goes_back=0, keep_common=1)

    def asked(name, tokens, begins=len(OPENING)):
        reply = queue.submit(name, tokens, 5, begins=begins)
        return [item[0] for item in reply if isinstance(item, tuple)], reply.reused

    first, reused = asked("one", new_conversation(1))
    assert first == fresh(new_conversation(1), 5) and reused == 0 and engine.history[(WHOLE, "one@common")] == OPENING
    longer = new_conversation(1) + first + [41, 42]
    assert asked("two", longer) == (fresh(longer, 5), len(new_conversation(1) + first) - 1)
    summary = [600, 601] + [700 + n for n in range(60)]
    assert asked("summary", summary, begins=0) == (fresh(summary, 5), 0)
    assert "two@read" not in kept_on(engine) and "one@common" in kept_on(engine)  # it took the conversation's place, not that
    summed_up = OPENING + [90, 91, 92, 93]
    assert asked("three", summed_up) == (fresh(summed_up, 5), len(OPENING))
    assert queue.kept_in_common == 1  # the same instructions are not kept twice


def test_with_one_place_in_common_a_short_beginning_does_not_take_a_long_ones_while_that_is_in_use():
    engine, now = KeepsAMatrix(), [0.0]
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=1, keep_least=4, goes_back=0, keep_common=1)
    queue._starts._clock = lambda: now[0]
    title = list(range(700, 712))  # another request's own instructions, less than half as long

    def asked(name, tokens, begins):
        reply = queue.submit(name, tokens, 5, begins=begins)
        return [item[0] for item in reply if isinstance(item, tuple)], reply.reused

    asked("one", new_conversation(1), len(OPENING))
    for n in range(3):
        assert asked(f"title-{n}", [*title, 800 + n, 900 + n], len(title)) == (fresh([*title, 800 + n, 900 + n], 5), 0)
        assert asked(f"new-{n}", new_conversation(2 + n), len(OPENING))[1] == len(OPENING)
    assert queue.kept_in_common == 1  # copied once
    now[0] += TALKING_S + 1
    asked("title-3", [*title, 1, 2], len(title))
    assert asked("title-4", [*title, 3, 4], len(title))[1] == len(title)  # nobody has used the long one lately: it gives way


def test_a_batch_takes_no_place_of_a_conversation_someone_may_go_on_with_and_has_all_of_it_once_they_have_left():
    engine, now = KeepsAMatrix(), [0.0]
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=1, keep_least=1, goes_back=0, keep_common=1)
    queue._starts._clock = lambda: now[0]

    def asked(name, tokens, kind="interactive", caller=""):
        reply = queue.submit(name, tokens, 5, kind=kind, caller=caller)
        return [item[0] for item in reply if isinstance(item, tuple)], reply.reused

    first, _ = asked("one", FIRST)
    pieces = [[500 + n, 600 + n, 700 + n, 800 + n] for n in range(3)]
    for n, piece in enumerate(pieces):  # a batch's jobs in between: answered as ever, and none of them kept
        assert asked(f"piece-{n}", piece, "batch", "somebody") == (fresh(piece, 5), 0)
        assert kept_on(engine) == ["one", "one@read"]
    longer = FIRST + first + [41, 42]
    written, reused = asked("two", longer)
    assert written == fresh(longer, 5) and reused >= len(FIRST) - 1  # the next turn reads only what is new
    now[0] += TALKING_S + 1  # they have gone: the batch's own are kept, for its jobs that begin alike
    asked("piece-3", OPENING + [1, 2, 3], "batch", "somebody")
    assert "piece-3" in kept_on(engine) and "two" not in kept_on(engine)
    asked("piece-4", OPENING + [4, 5, 6], "batch", "somebody")
    assert asked("piece-5", OPENING + [7, 8, 9], "batch", "somebody")[1] == len(OPENING)
    assert asked("three", FIRST)[0] == first and {"three", "three@read"} <= set(kept_on(engine))  # and someone's again takes their place


def test_where_jobs_go_back_a_few_tokens_a_new_conversation_is_kept_where_it_parts_too():
    engine, queue = ring_queue(2)
    a, b, c = (OPENING + [n] * 6 for n in (1, 2, 3))  # they part further back than a job goes
    turn(queue, "a", a)
    assert turn(queue, "b", b) == (fresh(b, 5), 0)
    assert engine.history[(WHOLE, "b@common")] == OPENING
    assert turn(queue, "c", c) == (fresh(c, 5), len(OPENING))
    assert not engine.refused


def test_where_jobs_can_be_taken_back_anywhere_nothing_more_is_kept_for_new_conversations():
    engine = FakeEngine()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, keep_common=1)
    turn(queue, "a", new_conversation(1))
    assert turn(queue, "b", new_conversation(2))[1] == len(OPENING)  # taken back to where they part
    assert kept_on(engine) == ["a", "b"] and queue.kept_in_common == 0


def test_a_parting_only_a_little_past_where_a_job_carried_on_from_is_not_kept_by_itself():
    engine = KeepsAMatrix()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=8, goes_back=0, keep_common=2)
    turn(queue, "a", OPENING + [1, 2, 3, 4, 5, 6])
    turn(queue, "b", OPENING + [1, 2, 9, 9, 9, 9])  # parts from a two tokens past the opening
    assert engine.history[(WHOLE, "b@common")] == OPENING + [1, 2]
    written, reused = turn(queue, "c", OPENING + [7, 7, 7, 7, 7, 7])  # parts from both where the opening ends
    assert reused == 0 and engine.history[(WHOLE, "c@common")] == OPENING
    written, reused = turn(queue, "d", OPENING + [1, 2, 9, 8, 8, 8])  # three past the opening: too little to keep
    assert reused == len(OPENING) + 2 and queue.kept_in_common == 2  # b's, which it shares all of
    written, reused = turn(queue, "e", OPENING + [1, 8, 8, 8, 8, 8])  # one past c's: carried on from c's, none kept
    assert written == fresh(OPENING + [1, 8, 8, 8, 8, 8], 5) and reused == len(OPENING) and queue.kept_in_common == 2


def test_a_device_with_no_room_for_what_is_kept_in_common_keeps_none_and_the_answer_is_the_same():
    class NoRoomForCopies(KeepsAMatrix):
        def fork(self, ref, job, as_job, upto=None):
            if as_job.endswith("@common"):
                raise NoRoom(f"no room for {as_job}")
            super().fork(ref, job, as_job, upto)

    engine = NoRoomForCopies()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=0, keep_common=1)
    turn(queue, "a", new_conversation(1))
    assert turn(queue, "b", new_conversation(2)) == (fresh(new_conversation(2), 5), 0)
    assert kept_on(engine) == ["a", "a@read", "b", "b@read"] and queue.kept_in_common == 0
    assert turn(queue, "c", new_conversation(3)) == (fresh(new_conversation(3), 5), 0)


def test_over_several_devices_reading_in_pieces_what_is_kept_in_common_stands_where_they_part_on_each():
    engines = KeepsAMatrix(), KeepsAMatrix()
    line = [(device("a", (FRONT,), engines[0]), FRONT), (device("b", (BACK,), engines[1]), BACK)]
    queue = JobQueue(HelpTheWaiting(), line, 1, keep=4, keep_least=1, goes_back=0, read_in=7, keep_common=1)
    a, b, c = (OPENING + list(range(n, n + 30)) for n in (1000, 2000, 3000))  # each goes on for several pieces more
    turn(queue, "a", a)
    answer = list(queue.submit("b", b, 5))
    assert [item[0] for item in answer if isinstance(item, tuple)] == fresh(b, 5)
    said = [item.done for item in answer if not isinstance(item, tuple)]  # how far it had read, as it read
    assert said == sorted(set(said)) and said[:6] == [7, 14, 21, 28, 35, len(OPENING) + 7] and said[-1] < len(b)  # counted on from where they part
    assert all(engine.history[(ref, "b@common")] == OPENING for engine, ref in zip(engines, (FRONT, BACK)))
    assert turn(queue, "c", c) == (fresh(c, 5), len(OPENING))


def test_another_callers_conversations_are_not_what_a_new_one_parts_from():
    engine, queue = matrix_queue(goes_back=0)
    list(queue.submit("a", new_conversation(1), 5, caller="one"))
    list(queue.submit("b", new_conversation(2), 5, caller="two"))
    assert kept_on(engine) == ["a", "a@read", "b", "b@read"] and queue.kept_in_common == 0


def test_unless_a_line_is_given_room_for_it_nothing_is_kept_in_common():
    engine = KeepsAMatrix()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=0)
    turn(queue, "a", new_conversation(1))
    assert turn(queue, "b", new_conversation(2)) == (fresh(new_conversation(2), 5), 0)
    assert kept_on(engine) == ["a", "a@read", "b", "b@read"] and queue.kept_in_common == 0
    assert turn(queue, "c", new_conversation(3)) == (fresh(new_conversation(3), 5), 0)


def test_with_room_for_one_in_common_the_one_least_lately_begun_from_gives_way_to_another():
    engine, queue = matrix_queue(goes_back=0)
    other = list(range(500, 540))
    for name, prompt in (("a", OPENING + [1, 1, 1]), ("b", OPENING + [2, 2, 2]), ("p", other + [1, 1, 1]), ("q", other + [2, 2, 2])):
        turn(queue, name, prompt)
    assert [job for job in kept_on(engine) if job.endswith("@common")] == ["q@common"] and queue.kept_in_common == 2
    assert turn(queue, "r", other + [3, 3, 3])[1] == len(other)


def test_a_line_said_to_go_back_anywhere_keeps_nothing_in_common_where_a_device_refuses_after_all():
    engine = KeepsAMatrix()  # the line was not told: nothing is kept of read prompts on it either
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, keep_common=1)
    turn(queue, "a", new_conversation(1))
    assert turn(queue, "b", new_conversation(2)) == (fresh(new_conversation(2), 5), 0)  # refused: read whole
    assert kept_on(engine) == ["a", "b"] and queue.kept_in_common == 0 and queue.began["lost"] == 1


def test_a_next_turn_whose_read_prompt_was_let_go_parts_from_no_other_conversation_and_keeps_nothing_in_common():
    engine = KeepsAMatrix()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=1, keep_least=1, goes_back=0, keep_common=1)
    one, _ = turn(queue, "one", new_conversation(1))
    list(queue.submit("aside", [7], 2, caller="another"))  # too short to keep as read: one more is kept, one let go
    assert kept_on(engine) == ["aside", "one"]
    trimmed = new_conversation(1) + one[1:] + [40, 41]  # begins with all of its own prompt, and parts in its answer
    assert turn(queue, "two", trimmed) == (fresh(trimmed, 5), 0)
    assert queue.kept_in_common == 0 and kept_on(engine) == ["two", "two@read"]


def test_what_is_kept_in_common_takes_no_conversations_place_and_each_ones_next_turn_reads_only_what_is_new():
    engine, queue = matrix_queue(goes_back=0)  # keeps four conversations, two places each, and one in common besides
    firsts = {name: turn(queue, name, new_conversation(n))[0] for n, name in enumerate("abcd")}
    assert kept_on(engine) == ["a", "a@read", "b", "b@common", "b@read", "c", "c@read", "d", "d@read"]
    for again in range(2):  # the four take turns, each answer written back otherwise than it was written
        for n, name in enumerate("abcd"):
            prompt = new_conversation(n) + firsts[name][1:] + [40 + again]
            written, reused = turn(queue, f"{name}{again}", prompt)
            # ... from its own read prompt: the prompt's last token, the four of the answer and the new one; then,
            # the turn asked again with another last token, that token only
            assert written == fresh(prompt, 5) and len(prompt) - reused == (6 if again == 0 else 1)
    assert "b@common" in kept_on(engine) and queue.kept_in_common == 1
    assert turn(queue, "e", new_conversation(9))[1] == len(OPENING)


def test_a_prompt_that_another_kept_prompt_begins_with_all_of_is_kept_as_read_only_once():
    engine, queue = matrix_queue(goes_back=0)
    turn(queue, "a", OPENING + [1, 2, 3, 4])
    shorter = OPENING + [1, 2]  # parts from a's nowhere before its own last token: what is kept of it as read is that
    assert turn(queue, "b", shorter) == (fresh(shorter, 5), 0)
    assert kept_on(engine) == ["a", "a@read", "b", "b@read"] and queue.kept_in_common == 0


def asked(queue, name, tokens, caller, n=5):
    answer = queue.submit(name, tokens, n, caller=caller)
    return [item[0] for item in answer if isinstance(item, tuple)], answer.reused


@pytest.mark.parametrize("goes_back", [None, 0])
def test_what_is_kept_of_one_caller_is_no_beginning_for_another(goes_back):
    """Neither the conversation nor what several of one caller's have in common: how soon an answer comes would tell what
    another had asked, a guess at a time."""
    engine = FakeEngine() if goes_back is None else KeepsAMatrix()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=goes_back, keep_common=1)
    asked(queue, "a1", new_conversation(1), "m:ada")
    asked(queue, "a2", new_conversation(2), "m:ada")
    assert queue.kept_in_common == (0 if goes_back is None else 1)
    for name, tokens, caller in (("b", new_conversation(1), "m:bo"), ("c", new_conversation(3), "m:cy")):
        assert asked(queue, name, tokens, caller) == (fresh(tokens, 5), 0)
    assert asked(queue, "a3", new_conversation(4), "m:ada")[1] > 0  # and the caller's own still is


@pytest.mark.parametrize("goes_back", [None, 0])
def test_a_caller_taken_out_leaves_nothing_kept_and_the_others_do(goes_back):
    engine = FakeEngine() if goes_back is None else KeepsAMatrix()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1, goes_back=goes_back)
    asked(queue, "a", FIRST, "m:ada")
    wrote, _ = asked(queue, "b", FIRST + [77], "m:bo")
    assert queue.forget_caller("m:ada") == (1 if goes_back is None else 2)
    assert [job for job in kept_on(engine) if job.startswith("a")] == [] and [job for job in kept_on(engine) if job.startswith("b")]
    assert asked(queue, "b2", FIRST + [77] + wrote + [40], "m:bo")[1] > 0
    assert queue.forget_caller("m:nobody") == 0
    assert asked(queue, "a2", FIRST, "m:ada")[1] == 0  # what of its still comes begins from nothing, and is not kept
    assert not [job for job in kept_on(engine) if job.startswith("a2")]


def test_a_job_that_still_writes_as_its_caller_is_taken_out_is_not_kept():
    engine = Stepped()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=4, keep_least=1)
    answer = queue.submit("a", FIRST, 5, caller="m:ada")
    engine.let(1)
    next(answer)
    queue.forget_caller("m:ada")
    engine.let(20)
    assert len(list(answer)) == 4
    until = time.monotonic() + 5
    while kept_on(engine) and time.monotonic() < until:
        time.sleep(0.01)
    assert kept_on(engine) == []


class Holds(KeepsAMatrix):
    """A device with room for so many jobs' states and no more, that counts how many it held at the most."""

    def __init__(self, most):
        super().__init__()
        self.most_states, self.at_most = most, 0

    def _another(self, ref, job):
        held = {j for (r, j) in self.history if r == ref} | {job}
        if len(held) > self.most_states:
            raise NoRoom(f"no room for {job}")
        self.at_most = max(self.at_most, len(held))

    def run(self, ref, job, **kwargs):
        self._another(ref, job)
        return super().run(ref, job, **kwargs)

    def fork(self, ref, job, as_job, upto=None):
        self._another(ref, as_job)
        return super().fork(ref, job, as_job, upto)


@pytest.mark.parametrize("written_back", [True, False])
def test_one_conversation_kept_never_takes_more_at_once_than_a_seat_and_its_two_states(written_back):
    """The copy of a turn's read prompt was made before the turn before was let go: a state more than the line was laid
    out for, from the second turn on. A device with no room for it kept none, and said nothing: where a program sends
    the answers back changed, each turn went on from the first one's prompt and read more and more again."""
    engine = Holds(3)
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=1, keep_least=1, goes_back=0)
    prompt, before = list(range(100, 130)), 0
    for n in range(6):
        wrote, reused = turn(queue, f"t{n}", prompt)
        assert wrote == fresh(prompt, 5) and reused >= before  # all of the turn before's prompt but its last token at the least
        before = len(prompt) - 1
        prompt = prompt + (wrote if written_back else wrote[2:]) + [40 + n] * 10
    assert engine.at_most == 3 and queue.not_kept == 0


def test_where_the_copy_cannot_be_made_the_next_turn_still_goes_on_from_the_state_this_one_began_from():
    class Refuses(KeepsAMatrix):
        refusing = False

        def fork(self, ref, job, as_job, upto=None):
            if self.refusing and as_job.endswith("@read"):
                raise NoRoom(f"no room for {as_job}")
            super().fork(ref, job, as_job, upto)

    engine = Refuses()
    queue = JobQueue(HelpTheWaiting(), [(device(engine=engine), WHOLE)], 1, keep=1, keep_least=1, goes_back=0)
    first = list(range(100, 130))
    wrote, _ = turn(queue, "a", first)
    second = first + wrote[2:] + [40] * 10  # (sent back changed: only the prompt as read is of use)
    engine.refusing = True
    wrote, reused = turn(queue, "b", second)
    assert wrote == fresh(second, 5) and reused == len(first) - 1
    assert queue.not_kept == 1 and "no room for b@read" in queue.not_kept_why
    engine.refusing = False
    third = second + wrote[2:] + [41] * 10
    wrote, reused = turn(queue, "c", third)
    assert wrote == fresh(third, 5) and reused == len(first) - 1  # not the whole of it again
    assert set(kept_on(engine)) == {"c", "c@read"}  # and nothing is left behind that nobody accounts for


MARKS = [901, 902]  # what gives the model its turn: the last tokens of every prompt here


def opened(queue, name, tokens, n=5, caller=""):
    """Asks with ``tokens`` and the marks that open an answer after them; what was written, and what was not read again."""
    given = queue.submit(name, [*tokens, *MARKS], n, opening=len(MARKS), caller=caller)
    return [item[0] for item in given if isinstance(item, tuple)], given.reused


def test_a_prompt_is_kept_as_it_stood_before_the_marks_that_open_its_answer():
    """So a request with another message in the answer's place (a tool that asks for a summary) begins with all of it."""
    engine, queue = matrix_queue(goes_back=0)
    one, _ = opened(queue, "one", FIRST)
    assert one == fresh(FIRST + MARKS, 5)
    assert engine.history[(WHOLE, "one@read")] == FIRST
    summary = FIRST + [700, 701]
    said, reused = opened(queue, "two", summary)
    assert reused == len(FIRST) and said == fresh(summary + MARKS, 5)


def test_what_two_ways_on_begin_with_stays_for_the_next_and_takes_no_copy():
    engine, queue = matrix_queue(goes_back=0)
    opened(queue, "one", FIRST)
    opened(queue, "two", FIRST + [700, 701])  # goes on otherwise than with one's answer
    assert "one@read" in kept_on(engine) and "one" not in kept_on(engine)  # its answer has no one to go on from it
    assert not [job for job in kept_on(engine) if job.endswith("@common")] and queue.kept_in_common == 0
    other = FIRST + [800, 801, 802]
    said, reused = opened(queue, "three", other)
    assert reused == len(FIRST) and said == fresh(other + MARKS, 5)


def test_a_turn_that_goes_on_with_the_answer_as_written_begins_from_the_answer_and_nothing_is_kept_in_common():
    engine, queue = matrix_queue(goes_back=0)
    one, _ = opened(queue, "one", FIRST)
    onward = FIRST + MARKS + one + [40, 41]
    said, reused = opened(queue, "two", onward)
    assert reused == len(FIRST + MARKS + one) - 1 and said == fresh(onward + MARKS, 5)  # (its last token was written, not read)
    assert kept_on(engine) == ["two", "two@read"]


def test_a_job_carried_to_another_line_is_kept_before_its_prompt_s_marks_and_not_before_what_it_wrote():
    engine, queue = matrix_queue(goes_back=0)
    given = queue.submit("one", [*FIRST, *MARKS, 31, 32], 3, prompt_ends=len(FIRST + MARKS), opening=len(MARKS))
    list(given)
    assert engine.history[(WHOLE, "one@read")] == FIRST


@pytest.mark.parametrize("opening", [0, 2])
def test_where_a_job_can_be_taken_back_the_marks_change_nothing(opening):
    queue = JobQueue(HelpTheWaiting(), [(device(engine=FakeEngine()), WHOLE)], 1, keep=4, keep_least=1, goes_back=None)
    list(queue.submit("one", FIRST + MARKS, 5, opening=opening))
    given = queue.submit("two", FIRST + [700], 5, opening=opening)
    assert [item[0] for item in given if isinstance(item, tuple)] == fresh(FIRST + [700], 5) and given.reused == len(FIRST)
