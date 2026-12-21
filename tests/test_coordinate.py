"""Carrying out work across devices, on an engine that needs no model."""

import threading
from dataclasses import replace

import time

import pytest
from fake_engine import After, FakeEngine, Stepped

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Part, Slot
from fjotur.coordinate import Pieces, generate, guess_and_check, helper_job, hedged, move_cut, one_pass, read_only, take_over

WHOLE = ChunkRef("m")
FRONT = ChunkRef("m", Part(0, 2, True, False))
BACK = ChunkRef("m", Part(2, None, False, True))
FRONT3 = ChunkRef("m", Part(0, 3, True, False))
BACK3 = ChunkRef("m", Part(3, None, False, True))
SMALL = ChunkRef("small")
PROMPT = [5, 6, 7]


def device(name, *refs, engine=None):
    engine = engine or FakeEngine()
    agent = DeviceAgent(name, engine, 1000)
    agent.assign([Slot("0", 4, None, frozenset(refs))])
    return agent, engine


@pytest.fixture
def devices():
    (y, y_engine), (x, x_engine), (z, _) = device("y", FRONT, FRONT3), device("x", BACK, BACK3, SMALL), device("z", WHOLE)
    return y, x, z, y_engine, x_engine


def alone(z, job="alone", n=12):
    return list(generate([(z, WHOLE)], job, PROMPT, n))


def test_a_line_over_two_devices_writes_what_one_device_writes(devices):
    y, x, z, *_ = devices
    assert list(generate([(y, FRONT), (x, BACK)], "job", PROMPT, 12)) == alone(z)


def test_a_prompt_read_in_pieces_is_followed_as_it_is_read_and_changes_nothing_that_is_written(devices):
    y, x, z, *_ = devices
    prompt = list(range(5, 15))  # ten positions: three pieces of three are read before the last one, which writes
    whole = list(generate([(z, WHOLE)], "whole", prompt, 6))
    for line, job in (([(z, WHOLE)], "alone"), ([(y, FRONT), (x, BACK)], "over two")):
        said = []
        assert list(generate(line, job, prompt, 6, read_in=3, read=said.append)) == whole
        assert said == [3, 6, 9]
    said = []
    assert list(generate([(z, WHOLE)], "short", prompt[:3], 6, read_in=3, read=said.append)) == \
        list(generate([(z, WHOLE)], "short again", prompt[:3], 6))
    assert said == []  # no longer than a piece: read in one pass, and nothing to say before the answer


def test_a_prompt_a_device_down_the_line_refuses_part_way_is_heard_of_without_a_piece_waiting_out_its_place():
    """A long prompt is read down a line of two devices in pieces, each sent while those ahead are still on the
    line. The second device has no room for the job past some position and refuses the piece that reaches it
    there. The reader stops the job everywhere and raises once the pieces on their way are back. One of them was
    on the first device asking where the job stood, behind the piece being read there: no stop reached it, it was
    read and handed on, and on the second device it waited for a place that never came, for as long as a piece
    may (here 3 pieces x 64 positions x 0.05 s = 9.6 s; with pieces of 512, 77 s). The refusal is heard of in the
    time the pieces on the line take, not after that wait."""
    from fjotur.engine import NoRoom

    class OneAtATime(FakeEngine):  # as an engine that computes one pass at a time: where a job stands is said after the pass it is on
        def __init__(self, each=0.0, room=None):
            super().__init__()
            self._one, self._each, self._room = threading.Lock(), each, room

        def tokens_read(self, ref, job):
            with self._one:
                return FakeEngine.tokens_read(self, ref, job)

        def run(self, ref, job, **kwargs):
            with self._one:
                time.sleep(self._each)
                if self._room is not None and FakeEngine.tokens_read(self, ref, job) >= self._room:
                    raise NoRoom(f"{job}: no memory left to remember more than {self._room} positions")
                return FakeEngine.run(self, ref, job, **kwargs)

    (y, _), (x, _) = device("y", FRONT, engine=OneAtATime(each=0.3)), device("x", BACK, engine=OneAtATime(room=128))
    said, began = [], time.monotonic()
    with pytest.raises(NoRoom, match="more than 128 positions"):
        read_only([(y, FRONT), (x, BACK)], "long", [5 + n % 40 for n in range(64 * 8)], read_in=64, read=said.append, start=0)
    assert said == [64, 128] and time.monotonic() - began < 5


def test_a_prompt_is_read_in_pieces_as_long_as_its_slowest_device_reads_in_a_second_while_others_are_on_the_line():
    others = [False]
    pieces = Pieces(512, others=lambda: others[0], wait_s=1.0, least=64)
    assert pieces.next() == 512  # alone on the line: the fastest way to read
    others[0] = True
    assert pieces.next() == 64  # nothing read yet to go by
    pieces.took(64, 0.96)  # 15 ms a position: 66 fit in a second
    assert pieces.next() == 64
    pieces.took(64, 0.32)  # 5 ms a position: 200 fit, a whole number of 64
    assert pieces.next() == 192
    assert pieces.next(ahead=3) == 64  # three may wait ahead of another's pass on one device: a third as long each
    pieces.took(64, 0.01)
    assert pieces.next() == 512  # never longer than alone
    pieces.took(64, 30.0)
    assert pieces.next() == 64  # never shorter than the least
    others[0] = False
    assert pieces.next() == 512
    assert Pieces(0, others=lambda: True).next() == 0  # not read in pieces at all
    assert Pieces(2, others=lambda: True).next() == 2  # a piece shorter than the least is the least


def test_a_prompt_read_beside_another_job_in_pieces_timed_as_it_goes_changes_nothing_that_is_written(devices):
    y, x, z, *_ = devices
    prompt = [5 + n % 9 for n in range(40)]
    whole = list(generate([(z, WHOLE)], "whole", prompt, 6))
    for line, job in (([(z, WHOLE)], "alone"), ([(y, FRONT), (x, BACK)], "over two")):
        now = [0.0]

        def clock():
            now[0] += 0.5  # each look at the clock half a second on, whatever was read in between
            return now[0]

        pieces, said = Pieces(16, others=lambda: True, wait_s=1.0, least=4, clock=clock), []
        assert list(generate(line, job, prompt, 6, read_in=pieces, read=said.append, start=0)) == whole
        steps = [b - a for a, b in zip([0, *said], said)]
        assert steps[0] == 4 and all(step % 4 == 0 for step in steps), steps  # short at first, whole leasts
    said = []
    reach = read_only([(y, FRONT), (x, BACK)], "read only", prompt, read_in=Pieces(16, others=lambda: True, least=4),
                      read=said.append, start=0)
    assert reach == len(prompt) and said[0] == 4


def test_the_hidden_state_goes_from_device_to_device_not_back_to_whoever_asked(devices):
    y, x, *_ = devices
    out = one_pass([(y, FRONT), (x, BACK)], "job", PROMPT)
    assert out.hidden is None and len(out.tokens) == 1


def test_guesses_that_are_often_wrong_do_not_change_what_is_written(devices):
    y, x, z, *_ = devices
    line, expected = [(y, FRONT), (x, BACK)], alone(z)
    for k in (1, 2, 4):
        got = list(guess_and_check(line, (x, SMALL), f"job-{k}", PROMPT, 12, guesses_per_round=k))
        assert [token for token, _ in got] == expected
        assert not all(kept for _, kept in got)  # the small model is a different model: it misses


def test_asking_for_a_round_of_guesses_in_one_request_changes_nothing_but_how_often_the_guesser_is_asked(devices):
    y, x, *_ = devices
    line = [(y, FRONT), (x, BACK)]
    for k in (1, 2, 5):
        each = list(guess_and_check(line, (x, SMALL), f"each-{k}", PROMPT, 12, guesses_per_round=k))
        asked_each = len(x.settled)
        once = list(guess_and_check(line, (x, SMALL), f"once-{k}", PROMPT, 12, guesses_per_round=k, one_request=True))
        assert once == each
        mine = [r for r in x.settled[asked_each:] if r.job == f"once-{k}" and r.kind == "generate"]
        assert mine and all(r.tokens <= k for r in mine)  # one piece of work per round, however many guesses


def test_a_guesser_that_writes_on_without_being_waited_for_changes_nothing_that_is_written(devices):
    from fjotur.coordinate import guess_ahead, stop_and_forget

    y, x, z, *_ = devices
    line, expected = [(y, FRONT), (x, BACK)], alone(z)
    for round_ in range(6):  # which guesses have arrived when the line looks is up to the threads
        got = list(guess_ahead(line, (x, SMALL), f"ahead-{round_}", PROMPT, 12, most=3))
        assert [token for token, _ in got] == expected
        stop_and_forget([(x, SMALL)], f"ahead-{round_}")
    # A guesser that is the same model is right every time: once its guesses arrive they are kept.
    kept = 0
    for round_ in range(6):
        got = list(guess_ahead(line, (z, WHOLE), f"same-{round_}", PROMPT, 12, most=3, ahead=5))
        assert [token for token, _ in got] == expected
        kept += sum(was_guess for _, was_guess in got)
        assert x.idle(f"same-{round_}", None, 5) and z.idle(f"same-{round_}", None, 5)
        stop_and_forget([(z, WHOLE)], f"same-{round_}")
    end = expected[5]
    cut = list(guess_ahead(line, (z, WHOLE), "ends", PROMPT, 12, stop={end}))
    assert [token for token, _ in cut] == expected[:6]


def test_a_guesser_being_set_right_when_the_writing_ends_is_not_left_writing():
    import threading
    from dataclasses import replace

    from fake_engine import FakeEngine, Stepped

    from fjotur.agent import DeviceAgent
    from fjotur.contract import Slot
    from fjotur.coordinate import guess_ahead, stop_and_forget

    class Wrong(FakeEngine):  # never guesses what the line chooses
        def run(self, *args, **kwargs):
            out = super().run(*args, **kwargs)
            return replace(out, tokens=tuple(token + 1 for token in out.tokens))

    line_engine = Stepped()
    main, guesser = DeviceAgent("m", line_engine, 1000), DeviceAgent("g", Wrong(), 1000)
    for agent in (main, guesser):
        agent.assign([Slot("0", 2, None, frozenset({WHOLE}))])
    held, calls, real_generate = threading.Event(), [], guesser.generate

    def slow_generate(*args, at=None, **kwargs):  # a setting-right reaches the guesser only once the test lets it
        if at is not None:
            calls.append(at)
            held.wait(5)
        return real_generate(*args, at=at, **kwargs)

    guesser.generate = slow_generate
    got, ended = [], []

    def write():
        got.extend(guess_ahead([(main, WHOLE)], (guesser, WHOLE), "late", PROMPT, 6, most=3))
        ended.append(time.time())

    writing = threading.Thread(target=write)
    writing.start()
    deadline = time.monotonic() + 5
    while not calls and time.monotonic() < deadline:  # the line's token is not what was guessed: a setting-right begins
        line_engine.let(1)
        time.sleep(0.01)
    assert calls, "the guesser was never set right"
    line_engine.let(50)  # the line writes the rest by itself, without waiting
    writing.join(0.5)
    held.set()  # now the request reaches the guesser, after the line has written everything
    writing.join(8)
    assert not writing.is_alive() and len(got) == 6 and not any(was_guess for _, was_guess in got)
    time.sleep(0.3)
    assert guesser.idle("late", WHOLE, 2) and not [w for w in guesser.live()["running"] if w["job"] == "late"]
    settled = len(guesser.settled)
    time.sleep(0.3)
    assert len(guesser.settled) == settled  # and nothing more is written for it afterwards
    stop_and_forget([(guesser, WHOLE)], "late")


def test_text_that_repeats_is_guessed_from_itself():
    from fjotur.lookup import repeats

    text = [1, 2, 3, 4, 5, 9, 9, 2, 3]
    assert repeats(text, 3) == [4, 5, 9]  # "2 3" was followed by "4 5 9" before
    assert repeats(text, 1) == [4]
    assert repeats([1, 2, 3, 7, 2, 3, 8, 2, 3], 2) == [8, 2]  # the latest earlier occurrence
    assert repeats([1, 2, 3, 4], 3) == []  # nothing has occurred twice
    assert repeats([5, 6, 5], 3) == []  # one token is not enough to go on
    assert repeats([5, 6, 5], 3, shortest=1) == [6, 5]
    assert repeats([], 3) == [] and repeats([1], 3) == []


def test_guesses_without_any_model_are_checked_like_any_other_and_change_nothing(devices):
    from fjotur.coordinate import guess_ahead

    y, x, z, *_ = devices
    line, expected = [(y, FRONT), (x, BACK)], alone(z)
    said = []

    def right_every_other_time(text, most):  # what follows, when asked for the second, fourth, ... time
        said.append(len(text))
        return expected[len(text) - len(PROMPT):][:most] if len(said) % 2 == 0 else [999]

    kept = {}
    got = list(guess_ahead(line, None, "no-model", PROMPT, 12, most=3, otherwise=right_every_other_time, kept_from=kept))
    assert [token for token, _ in got] == expected
    assert sum(was_guess for _, was_guess in got) == kept["otherwise"] > 0 and "guesser" not in kept
    # With a guesser too, the second source is asked only when the guesser has nothing ready.
    both = list(guess_ahead(line, (z, WHOLE), "both", PROMPT, 12, most=3, otherwise=lambda text, most: [999]))
    assert [token for token, _ in both] == expected


def test_how_many_guesses_a_pass_checks_follows_what_checking_costs_and_how_often_guesses_are_right():
    from fjotur.coordinate import how_many_to_check

    steep = {0: 35.4, 1: 36.6, 2: 40.5, 3: 49.6, 4: 60.5, 6: 93.3, 8: 113.5}  # measured on one device
    assert how_many_to_check(steep, 0.6, 8) == 2 and how_many_to_check(steep, 0.9, 8) == 3
    assert how_many_to_check(steep, 0.02, 8) == 0  # guesses this bad are not worth a longer pass
    assert how_many_to_check(steep, 0.9, 1) == 1  # never more than allowed
    flat = {k: 30.0 + 0.1 * k for k in range(9)}
    assert how_many_to_check(flat, 0.6, 8) == 8  # where more guesses cost almost nothing, check them all


def test_a_source_that_is_always_wrong_stops_being_asked_once_its_record_shows_it(devices):
    from fjotur.coordinate import guess_ahead

    y, x, z, *_ = devices
    asked = []

    def wrong(text, most):
        asked.append(most)
        return [999] * most

    costs = {0: 10.0, 1: 13.0}  # a guess must be right about one time in three to be worth checking
    got = list(guess_ahead([(y, FRONT), (x, BACK)], None, "bad", PROMPT, 12, most=1, otherwise=wrong, pass_ms=costs))
    assert [token for token, _ in got] == alone(z) and not any(was_guess for _, was_guess in got)
    assert 0 < len(asked) <= 6  # a few rounds, not every one (the same pass may ask it twice)


def test_a_guesser_whose_guesses_stop_being_worth_checking_is_told_to_stop():
    from dataclasses import replace

    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.contract import Slot
    from fjotur.coordinate import guess_ahead, stop_and_forget

    class Wrong(FakeEngine):
        def run(self, *args, **kwargs):
            out = super().run(*args, **kwargs)
            return replace(out, tokens=tuple(token + 1 for token in out.tokens))

    main, guesser, alone_ = (DeviceAgent(name, engine, 1000) for name, engine in
                             (("m", FakeEngine()), ("g", Wrong()), ("a", FakeEngine())))
    for agent in (main, guesser, alone_):
        agent.assign([Slot("0", 2, None, frozenset({WHOLE}))])
    expected = list(generate([(alone_, WHOLE)], "alone", PROMPT, 40))
    costs = {0: 10.0, 1: 13.0}  # a guess must be right about one time in three to be worth checking
    got = list(guess_ahead([(main, WHOLE)], (guesser, WHOLE), "bad", PROMPT, 40, most=1, pass_ms=costs))
    assert [token for token, _ in got] == expected and not any(was_guess for _, was_guess in got)
    assert guesser.idle("bad", WHOLE, 2)
    runs = sum(1 for r in guesser.settled if r.job == "bad" and r.kind == "generate")
    assert runs < 20  # it was set right a few times and then left alone, not once for every token written
    stop_and_forget([(guesser, WHOLE)], "bad")


def test_a_guesser_that_could_not_be_set_right_is_asked_where_it_stands_and_goes_on(devices):
    from fjotur.coordinate import guess_ahead, stop_and_forget

    y, x, z, *_ = devices
    line, expected, real, failed = [(y, FRONT), (x, BACK)], alone(z), z.generate, []

    def fails_once(*args, at=None, **kwargs):  # the first setting-right is lost on the way
        if at is not None and not failed:
            failed.append(at)
            z.rewind(WHOLE, args[2], 1)  # and the guesser is not where it was thought to be
            raise OSError("the request was lost")
        return real(*args, at=at, **kwargs)

    z.generate = fails_once
    try:
        for round_ in range(4):
            failed.clear()
            got = list(guess_ahead(line, (z, WHOLE), f"lost-{round_}", PROMPT, 12, most=2, ahead=3))
            assert [token for token, _ in got] == expected
            stop_and_forget([(z, WHOLE)], f"lost-{round_}")
    finally:
        z.generate = real


def test_guesses_from_the_same_model_are_all_kept(devices):
    y, x, z, *_ = devices
    got = list(guess_and_check([(y, FRONT), (x, BACK)], (z, WHOLE), "job", PROMPT, 12, guesses_per_round=3))
    assert [token for token, _ in got] == alone(z, "ref")
    # Each round keeps its three guesses and adds the line's own next token.
    assert [kept for _, kept in got] == [True, True, True, False] * 3


def test_a_job_carries_on_after_the_cut_is_moved(devices):
    y, x, z, y_engine, x_engine = devices
    old, new = [(y, FRONT), (x, BACK)], [(y, FRONT3), (x, BACK3)]
    stream = generate(old, "job", PROMPT, 6)
    before = [next(stream) for _ in range(6)]
    move_cut("job", old, new)
    after = list(generate(new, "job", [before[-1]], 6))
    assert before + after == alone(z)
    # The old chunks no longer remember the job; the new ones do.
    assert (FRONT, "job") not in y_engine.history and (BACK, "job") not in x_engine.history
    assert (FRONT3, "job") in y_engine.history and (BACK3, "job") in x_engine.history


def test_moving_a_cut_refuses_chunks_that_disagree(devices):
    y, x, *_ = devices
    one_pass([(y, FRONT), (x, BACK)], "job", PROMPT)
    y.run("extra", FRONT, "job", tokens=[1])  # the front half is now one token ahead
    with pytest.raises(ValueError, match="disagree"):
        move_cut("job", [(y, FRONT), (x, BACK)], [(y, FRONT3), (x, BACK3)])


# -- a helper writes first and the main line takes over


def forgotten(agent, engine, job):
    """Nothing of the job is left on the device, and nothing else was lost."""
    return not agent.live()["running"] and not any(j == job for _, j in engine.history) and engine.loaded


def test_the_main_line_takes_over_from_a_helper_and_writes_the_same(devices):
    y, x, z, *_ = devices
    h, h_engine = device("h", WHOLE)
    got = list(take_over([(h, WHOLE)], [(y, FRONT), (x, BACK)], "job", PROMPT, 12, After(5)))
    assert [token for token, _ in got] == alone(z)
    assert [by_helper for _, by_helper in got] == [True] * 5 + [False] * 7
    assert forgotten(h, h_engine, helper_job("job"))


def test_a_helper_writes_the_whole_answer_when_the_main_line_never_frees_up(devices):
    y, x, z, y_engine, x_engine = devices
    h, h_engine = device("h", WHOLE)
    got = list(take_over([(h, WHOLE)], [(y, FRONT), (x, BACK)], "job", PROMPT, 12, After(10**9)))
    assert got == [(token, True) for token in alone(z)]
    assert not y_engine.history and not x_engine.history and forgotten(h, h_engine, helper_job("job"))


def test_walking_away_during_a_takeover_stops_the_helper(devices):
    y, x, *_ = devices
    h, h_engine = device("h", WHOLE)
    stream = take_over([(h, WHOLE)], [(y, FRONT), (x, BACK)], "job", PROMPT, 12, After(10**9))
    next(stream), next(stream)
    stream.close()
    assert forgotten(h, h_engine, helper_job("job")) and h_engine.steps == 2


def test_only_the_same_model_may_take_over_or_be_a_second_copy(devices):
    y, x, z, *_ = devices
    with pytest.raises(ValueError, match="not the same model"):
        next(take_over([(x, SMALL)], [(z, WHOLE)], "job", PROMPT, 4, After(1)))
    with pytest.raises(ValueError, match="not the same model"):
        hedged([(z, WHOLE)], [(x, SMALL)], "job", PROMPT, 4)
    with pytest.raises(ValueError, match="may not use a device of the main line"):
        hedged([(y, FRONT), (x, BACK)], [(x, BACK)], "job", PROMPT, 4)


# -- two copies of one job, one answer


def test_a_helper_that_finishes_before_the_main_line_starts_gives_the_answer(devices):
    *_, z, _, _ = devices
    m, m_engine = device("m", WHOLE)
    h, h_engine = device("h", WHOLE)
    main_free = threading.Event()  # the main line is busy with something else throughout
    hedge = hedged([(m, WHOLE)], [(h, WHOLE)], "job", PROMPT, 12, main_free)
    assert list(hedge) == [(token, True) for token in alone(z)]
    assert hedge.wait(5) and not m_engine.history and not m.live()["running"]
    assert (WHOLE, helper_job("job")) in h_engine.history  # the answer's state stays with whoever gave it


def test_the_main_line_wins_as_soon_as_it_writes_and_the_helper_is_stopped_and_forgotten(devices):
    *_, z, _, _ = devices
    m, m_engine = device("m", WHOLE)
    h, h_engine = device("h", WHOLE, engine=Stepped())
    h_engine.let(3)  # the helper gets three tokens in, then is mid-way through its fourth
    main_free = threading.Event()
    hedge = hedged([(m, WHOLE)], [(h, WHOLE)], "job", PROMPT, 12, main_free)
    while h_engine.steps < 3:
        h_engine.waiting.wait(5)
    main_free.set()
    assert list(hedge) == [(token, False) for token in alone(z)]
    # Delivered without waiting for the helper, which is still inside a pass.
    assert h.live()["running"]
    h_engine.let(20)
    assert hedge.wait(5) and forgotten(h, h_engine, helper_job("job"))
    assert h_engine.steps <= 5 and (WHOLE, "job") in m_engine.history


def test_a_helper_that_fails_does_not_touch_the_main_line(devices):
    *_, z, _, _ = devices
    m, _ = device("m", WHOLE)
    h, _ = device("h")  # the helper's device never loaded the model
    hedge = hedged([(m, WHOLE)], [(h, WHOLE)], "job", PROMPT, 12)
    assert list(hedge) == [(token, False) for token in alone(z)] and hedge.wait(5)


def test_walking_away_from_two_copies_stops_both(devices):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=Stepped())
    m_engine.let(2)
    hedge = hedged([(m, WHOLE)], [(h, WHOLE)], "job", PROMPT, 12)
    next(hedge), next(hedge)
    hedge.close()
    m_engine.let(20), h_engine.let(20)
    assert hedge.wait(5)
    assert forgotten(m, m_engine, "job") and forgotten(h, h_engine, helper_job("job"))
    assert m_engine.steps <= 4 and h_engine.steps <= 2


def test_the_state_of_the_answer_that_was_used_is_never_cleaned_up_by_mistake(devices):
    # The copy that won reports its last token a moment before its thread ends;
    # stopping "whatever is still running" in that moment would forget the winner.
    import sys

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for round_ in range(300):
            (m, m_engine), (h, h_engine) = device("m", WHOLE), device("h", WHOLE)
            job = f"job-{round_}"
            helper_wins = round_ % 2 == 0
            hedge = hedged([(m, WHOLE)], [(h, WHOLE)], job, PROMPT, 3, threading.Event() if helper_wins else None)
            used = {by_helper for _, by_helper in hedge}
            assert hedge.wait(5) and not hedge.cleanup_errors
            if used == {True}:
                assert (WHOLE, helper_job(job)) in h_engine.history and (WHOLE, job) not in m_engine.history
            else:
                assert (WHOLE, job) in m_engine.history and (WHOLE, helper_job(job)) not in h_engine.history
    finally:
        sys.setswitchinterval(interval)


@pytest.mark.parametrize("stopped_in", ["front", "back"])
def test_a_main_line_over_two_devices_that_loses_part_way_through_a_pass_leaves_nothing(devices, stopped_in):
    *_, z, _, _ = devices
    (y, y_engine), (x, x_engine) = device("y", FRONT, engine=Stepped()), device("x", BACK, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=Stepped())
    if stopped_in == "back":
        y_engine.let(1)
    hedge = hedged([(y, FRONT), (x, BACK)], [(h, WHOLE)], "job", PROMPT, 12)
    busy = y_engine if stopped_in == "front" else x_engine
    assert busy.waiting.wait(5)  # the main line is inside its first pass, on that device
    h_engine.let(12)
    assert list(hedge) == [(token, True) for token in alone(z)]
    assert (y if stopped_in == "front" else x).live()["running"]  # answered without waiting for the main line
    y_engine.let(20), x_engine.let(20)
    assert hedge.wait(5) and not hedge.cleanup_errors
    assert forgotten(y, y_engine, "job") and forgotten(x, x_engine, "job")
    if stopped_in == "front":
        assert x_engine.steps == 0  # a cancelled pass is not handed on
    assert y.settled[-1].outcome == "cancelled" if stopped_in == "front" else x.settled[-1].outcome == "cancelled"


# -- writing ends at an end token


def until_end(tokens, end):
    return tokens[: tokens.index(end) + 1]


def test_writing_ends_after_an_end_token_whichever_way_the_job_is_carried_out(devices):
    y, x, z, y_engine, x_engine = devices
    whole, line = alone(z), [(y, FRONT), (x, BACK)]
    end = whole[6]
    expected = until_end(whole, end)
    assert 1 < len(expected) < len(whole)
    assert list(generate([(z, WHOLE)], "one", PROMPT, 12, stop={end})) == expected
    assert list(generate(line, "split", PROMPT, 12, stop={end})) == expected
    assert x_engine.steps == len(expected)  # the line made no pass after the end
    for k in (1, 3, 4):
        got = guess_and_check(line, (x, SMALL), f"guess-{k}", PROMPT, 12, guesses_per_round=k, stop={end})
        assert [token for token, _ in got] == expected

    h, h_engine = device("h", WHOLE)
    got = list(take_over([(h, WHOLE)], line, "late", PROMPT, 12, After(3), stop={end}))
    assert got == [(token, i < 3) for i, token in enumerate(expected)]
    # An answer the helper has already ended is not handed over, whatever the main line's state.
    got = list(take_over([(h, WHOLE)], line, "early", PROMPT, 12, After(1), stop={whole[0]}))
    assert got == [(whole[0], True)] and not any(job == "early" for _, job in x_engine.history)

    (m, m_engine), (h2, _) = device("m", WHOLE), device("h2", WHOLE)
    hedge = hedged([(m, WHOLE)], [(h2, WHOLE)], "held", PROMPT, 12, threading.Event(), stop={end})
    assert list(hedge) == [(token, True) for token in expected] and hedge.wait(5)
    hedge = hedged([(m, WHOLE)], [(device("gone")[0], WHOLE)], "main", PROMPT, 12, stop={end})
    assert list(hedge) == [(token, False) for token in expected] and hedge.wait(5)
    assert m_engine.steps == len(expected)



class Off(FakeEngine):
    """A model that never agrees with the others: every choice is one off."""

    def run(self, *args, **kwargs):
        out = super().run(*args, **kwargs)
        return replace(out, tokens=tuple(token + 1 for token in out.tokens))


def test_a_guesser_that_is_never_right_is_given_up_on_and_costs_only_a_few_rounds(devices):
    y, x, z, *_ = devices
    wrong, wrong_engine = device("w", SMALL, engine=Off())
    line, expected = [(y, FRONT), (x, BACK)], list(generate([(z, WHOLE)], "alone", PROMPT, 40))
    got = list(guess_and_check(line, (wrong, SMALL), "job", PROMPT, 40, guesses_per_round=2, give_up_below=0.5, window=4))
    assert [token for token, _ in got] == expected and not any(kept for _, kept in got)
    assert wrong_engine.steps == 4 * 2  # four rounds of two guesses, then never asked again
    # Without the give-up it would have been asked for two guesses for every one of the 40 tokens.
    never, never_engine = device("n", SMALL, engine=Off())
    list(guess_and_check(line, (never, SMALL), "job2", PROMPT, 40, guesses_per_round=2))
    assert never_engine.steps == 40 * 2 - 1  # the last round has one token left to write, so one guess


def test_a_guesser_that_is_always_right_is_never_given_up_on(devices):
    y, x, z, *_ = devices
    got = list(guess_and_check([(y, FRONT), (x, BACK)], (z, WHOLE), "job", PROMPT, 40, guesses_per_round=3,
                               give_up_below=2.5, window=4))
    assert [token for token, _ in got] == list(generate([(z, WHOLE)], "ref", PROMPT, 40))
    assert sum(kept for _, kept in got) == 30


def test_a_prompt_read_on_one_device_and_answered_on_another_gives_the_answer_either_gives_alone(devices):
    from fjotur.coordinate import read_elsewhere

    *_, z, _, _ = devices
    reader, reader_engine = device("r", WHOLE)
    expected = alone(z)
    assert list(read_elsewhere((reader, WHOLE), (z, WHOLE), "job", PROMPT, 12)) == expected
    assert not reader_engine.history and reader.live()["running"] == []  # the reader has let go of it
    assert [s.kind for s in reader.settled] == ["run"] and reader.settled[0].read == len(PROMPT)
    assert list(read_elsewhere((reader, WHOLE), (z, WHOLE), "one", PROMPT, 1)) == expected[:1]
    assert list(read_elsewhere((reader, WHOLE), (z, WHOLE), "ends", PROMPT, 12, stop={expected[3]})) == expected[:4]


def test_a_reader_that_cannot_hand_the_job_over_still_forgets_it(devices):
    from fjotur.agent import AgentError
    from fjotur.coordinate import read_elsewhere

    reader, reader_engine = device("r", WHOLE)
    nowhere, _ = device("n", SMALL)  # does not hold the model
    with pytest.raises(AgentError):
        list(read_elsewhere((reader, WHOLE), (nowhere, WHOLE), "job", PROMPT, 12))
    assert not reader_engine.history


def test_moving_a_cut_keeps_what_a_table_step_remembers_from_whichever_chunk_held_it():
    from fjotur.contract import Array, JobState, LayerState, TableState
    from fjotur.coordinate import move_cut

    def array(n):
        return Array((n,), "int16", bytes(2 * n))

    class Agent:
        def __init__(self, name, state=None):
            self.name, self.state, self.taken, self.dropped = name, state, None, []

        def export_state(self, ref, job):
            return self.state

        def import_state(self, ref, job, state):
            self.taken = state

        def drop(self, job, ref):
            self.dropped.append(ref)

    first = Agent("a", JobState(5, {0: LayerState(array(1), array(1))}, "m"))
    second = Agent("b", JobState(5, {1: LayerState(array(1), array(1))}, "m", tables={1: TableState(array(9), array(2))}))
    target = Agent("c")
    move_cut("j", [(first, "r0"), (second, "r1")], [(target, "whole")])
    assert set(target.taken.layers) == {0, 1} and set(target.taken.tables) == {1}


def test_moving_a_cut_keeps_what_positions_are_chosen_by_from_whichever_chunk_held_it():
    from fjotur.contract import Array, ChosenState, JobState, LayerState
    from fjotur.coordinate import move_cut

    def array(n, kind="int16"):
        return Array((n,), kind, bytes(2 * n if kind == "int16" else 8 * n))

    class Agent:
        def __init__(self, name, state=None):
            self.name, self.state, self.taken = name, state, None

        def export_state(self, ref, job):
            return self.state

        def import_state(self, ref, job, state):
            self.taken = state

        def drop(self, job, ref):
            pass

    first = Agent("a", JobState(5, {0: LayerState(array(1), array(1))}, "m"))
    second = Agent("b", JobState(5, {3: LayerState(array(1), array(1))}, "m", chosen={3: ChosenState(array(4), array(2, "int64"))}))
    target = Agent("c")
    move_cut("j", [(first, "r0"), (second, "r1")], [(target, "whole")])
    assert set(target.taken.chosen) == {3}
