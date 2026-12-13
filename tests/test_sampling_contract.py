"""What a request may ask of a draw beyond a temperature, as the parts exchange it."""

import pytest
from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Part, Sampling, Slot, penalty_of, top_p_of
from fjotur.coordinate import generate
from fjotur.dispatch import HelpTheWaiting
from fjotur.jobs import JobQueue

WHOLE = ChunkRef("m")


def test_a_share_of_the_chance_and_a_penalty_are_taken_to_whole_numbers_as_the_rules_say():
    assert top_p_of(1) == top_p_of(1.0) == 65536  # only 1 itself keeps everything
    assert top_p_of(0.95) == 62259 and top_p_of(0.8) == 52429
    assert top_p_of(1 - 2**-30) == 65535 and top_p_of(2**-30) == 1
    for bad in (0, -0.1, 1.01, float("nan")):
        with pytest.raises(ValueError):
            top_p_of(bad)
    assert penalty_of(1.5) == 6144 and penalty_of(-0.25) == -1024 and penalty_of(8) == 32768
    assert penalty_of(-0.5 / 4096) == 0 and penalty_of(0.5 / 4096) == 1  # halves upward
    for bad in (8.5, -9, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            penalty_of(bad)


def test_what_a_sampling_may_hold():
    assert not Sampling(0.7, 1).narrowed and not Sampling().counts
    assert Sampling(0.7, 1, top_k=20).narrowed and not Sampling(0.7, 1, top_k=20).counts
    assert Sampling(presence=1).counts and Sampling(frequency=-1, counted_from=4).narrowed
    for bad in ({"top_k": 0}, {"top_k": True}, {"top_p": 0}, {"top_p": 65537}, {"top_p": 0.5},
                {"presence": 32769}, {"frequency": 1.5}, {"counted_from": -1}):
        with pytest.raises(ValueError):
            Sampling(0.7, 1, **bad)


class Draws(FakeEngine):
    draws_narrowed = True

    def __init__(self):
        super().__init__()
        self.beside = []

    def run(self, ref, job, *, tokens=None, hidden=None, **kwargs):
        if hidden is not None:
            self.beside.append(None if tokens is None else list(tokens))
            tokens = None
        return super().run(ref, job, tokens=tokens, hidden=hidden, **kwargs)


def line(back_engine, prefix=""):
    front, back = ChunkRef("m", Part(0, 2, True, False)), ChunkRef("m", Part(2, None, False, True))
    a, b = DeviceAgent(prefix + "a", FakeEngine(), 1000), DeviceAgent(prefix + "b", back_engine, 1000)
    a.assign([Slot("0", 2, None, frozenset({front}))])
    b.assign([Slot("0", 2, None, frozenset({back}))])
    return [(a, front), (b, back)]


def test_a_queue_takes_a_penalty_only_counted_from_somewhere_and_a_narrowed_draw_only_where_it_is_made():
    queue = JobQueue(HelpTheWaiting(), line(FakeEngine()), 1)
    with pytest.raises(ValueError, match="does not draw"):
        queue.submit("j", [1, 2, 3], 2, Sampling(0.7, 1, top_p=100))
    queue = JobQueue(HelpTheWaiting(), line(Draws()), 1)
    with pytest.raises(ValueError, match="counted_from"):
        queue.submit("j", [1, 2, 3], 2, Sampling(presence=1))
    assert queue.draws_narrowed()
    answer = queue.submit("k", [1, 2, 3], 2, Sampling(presence=1, counted_from=3))
    assert len([item for item in answer if isinstance(item, tuple)]) == 2


def test_a_prompt_read_in_pieces_still_hands_the_chooser_every_token_a_penalty_counts():
    engine = Draws()
    prompt = list(range(10, 21))
    written = list(generate(line(engine), "j", prompt, 3, Sampling(presence=1, counted_from=5), read_in=4, start=0))
    assert len(written) == 3
    assert [token for given in engine.beside for token in given] == prompt + written[:-1]


def test_a_device_refuses_a_pass_a_penalty_would_be_counted_wrong_in():
    from fjotur.agent import AgentError
    from fjotur.contract import Array

    (a, front), (b, back) = line(Draws())
    with pytest.raises(AgentError, match="counted_from"):
        a.run("c", front, "j", tokens=[1, 2, 3], sampling=Sampling(presence=1), then=[(b, back)])
    with pytest.raises(AgentError, match="counted_from"):
        list(b.generate("c", back, "k", [1, 2], 2, Sampling(frequency=1)))
    hidden = Array((3,), "int64", bytes(24))  # as a device of an earlier release hands on: the hidden state alone
    with pytest.raises(AgentError, match="hidden state alone"):
        b.run("c", back, "j", hidden=hidden, sampling=Sampling(presence=1, counted_from=0))
    assert b.run("c", back, "j", hidden=hidden, sampling=Sampling(0.7, 1, top_k=3)).tokens  # nothing counted: nothing needed


def test_a_draw_beyond_a_temperature_goes_only_to_helpers_whose_chooser_draws_so():
    from fjotur.jobs import _Job

    drawing, plain = line(Draws(), "drawing."), line(FakeEngine(), "plain.")
    queue = JobQueue(HelpTheWaiting(), line(Draws()), 1, helpers={"drawing": (drawing, 1), "plain": (plain, 1)})
    narrowed = _Job("n", [1, 2], 2, Sampling(0.7, 1, top_p=100), frozenset(), kind="batch")
    assert queue._may(narrowed) == frozenset({"drawing"})
    assert queue._may(_Job("t", [1, 2], 2, Sampling(0.7, 1), frozenset(), kind="batch")) is None  # any, as before
    kept = _Job("m", [1, 2], 2, Sampling(0.7, 1, top_p=100), frozenset(), kind="batch", machines=frozenset({"plain"}))
    assert queue._may(kept) == frozenset()  # where its content may go, none draws so


def test_a_job_drawn_with_a_penalty_may_be_guessed_for_by_a_guesser_that_takes_its_best():
    from fjotur.coordinate import guess_and_check

    small = ChunkRef("small")
    guesser = DeviceAgent("g", FakeEngine(), 1000)  # draws by a temperature alone: it proposes, it does not choose
    guesser.assign([Slot("0", 2, None, frozenset({small}))])
    prompt, counting = [5, 6, 7], Sampling(presence=4096, counted_from=3)
    plain = list(generate(line(Draws(), "p."), "j", prompt, 10, counting))
    engine = Draws()
    guessed = [token for token, _ in guess_and_check(line(engine, "g."), (guesser, small), "j", prompt, 10, 3, counting)]
    assert guessed == plain
    assert all(given is not None for given in engine.beside)  # every checking pass came with what it counts
