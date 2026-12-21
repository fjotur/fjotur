"""Jobs on a main line whose last device has the model's own guessing layer: every pass feeds the layer, a job is
written checking its drafts once the costs are known, what is kept of it is its text, and a later job of the same
caller drafts from its first pass."""

import ssl
import threading
import time

import pytest
from fake_engine import LAYERS, FakeEngine, choice

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Part, Slot
from fjotur.coordinate import DraftingLine, generate, guess_ahead, guess_and_check, read_only
from fjotur.dispatch import HelpTheWaiting
from fjotur.jobs import JobQueue
from fjotur.measure import time_drafting
from fjotur.place import DraftCosts

FRONT = ChunkRef("m", Part(0, 2, True, False))
BACK = ChunkRef("m", Part(2, None, False, True))
SMALL = ChunkRef("small")
PROMPT = [5, 6, 7, 8, 9, 10, 11]
COSTS = DraftCosts({0: 10.0, 1: 11.0, 2: 12.0, 3: 13.0}, 0.5)


def own_next(text, n):
    text, out = list(text), []
    for _ in range(n):
        out.append(choice(text))
        text.append(out[-1])
    return out


def drafting_line(wrong_from=None, seats=4):
    back = FakeEngine()
    back.drafting, back.drafts_wrong_from = True, wrong_from
    front = DeviceAgent("a", FakeEngine(), 1000)
    front.assign([Slot("0", seats, None, frozenset({FRONT}))])
    last = DeviceAgent("b", back, 1000)
    last.assign([Slot("0", seats, None, frozenset({BACK, SMALL}))])
    return DraftingLine([(front, FRONT), (last, BACK)]), back, last


def every_pass_reached_the_layer(back, since=0):
    passes = [entry for entry in back.pass_log[since:] if entry[0] == BACK]  # (not a guesser's, held on the same fake)
    return passes and all(given and draft is not None for _, _, given, draft in passes)


def test_every_way_a_line_is_read_or_written_on_feeds_its_guessing_layer():
    line, back, last = drafting_line()
    assert list(generate(line, "plain", PROMPT, 6)) == own_next(PROMPT, 6)
    assert list(generate(line, "pieces", PROMPT, 6, read_in=2, start=0)) == own_next(PROMPT, 6)
    read_only(line, "read", PROMPT, read_in=3, start=0)
    assert [t for t, _ in guess_and_check(line, (last, SMALL), "checked", PROMPT, 6, 2)] == own_next(PROMPT, 6)
    assert every_pass_reached_the_layer(back)
    # And the layer followed each of them from its first position: asked now, they draft.
    for job in ("plain", "pieces", "checked"):
        assert back.follows[(BACK, job)]


def stands_on_its_text(line, job, written):
    """Each device has read the text but its last token, which no pass has read yet (as ``generate`` leaves it), and
    nothing the line chose against: a job carried on from there reads that token and what follows."""
    for agent, ref in line:
        assert agent._engine.history[(ref, job)] == [*PROMPT, *written[:-1]]


@pytest.mark.parametrize("wrong_from", [None, 0, 1])
@pytest.mark.parametrize("n", range(1, 11))
def test_writing_with_drafts_leaves_the_line_standing_on_its_text_however_it_ends(wrong_from, n):
    # Some of these end on drafts that did not hold, some on one that did (the last token asked for was a draft).
    line, back, _ = drafting_line(wrong_from)
    written = [t for t, _ in guess_ahead(line, None, "j", PROMPT, n, most=3, drafting=True)]
    assert written == own_next(PROMPT, n)
    stands_on_its_text(line, "j", written)


@pytest.mark.parametrize("n", range(1, 11))
def test_writing_with_guesses_that_hold_leaves_the_line_standing_on_its_text(n):
    line, _, _ = drafting_line()
    written = [t for t, _ in guess_ahead(list(line), None, "j", PROMPT, n, most=4, otherwise=lambda text, k: own_next(text, k))]
    assert written == own_next(PROMPT, n)
    stands_on_its_text(line, "j", written)


@pytest.mark.parametrize("at", range(6))
def test_writing_that_stops_on_a_guess_that_held_leaves_nothing_after_it_read(at):
    line, _, _ = drafting_line()
    end = own_next(PROMPT, 6)[at]
    written = [t for t, _ in guess_ahead(list(line), None, "j", PROMPT, 9, most=4, stop={end},
                                         otherwise=lambda text, k: own_next(text, k))]
    assert written == own_next(PROMPT, at + 1) and written[-1] == end
    stands_on_its_text(line, "j", written)


def test_a_job_given_up_halfway_leaves_the_line_standing_on_what_was_given():
    line, _, _ = drafting_line()
    stream = guess_ahead(list(line), None, "j", PROMPT, 9, most=4, otherwise=lambda text, k: own_next(text, k))
    written = [next(stream)[0] for _ in range(2)]  # the first pass checked four guesses; two are taken
    stream.close()
    stands_on_its_text(line, "j", written)


def answer(queue, name, tokens, n, caller="c"):
    return [token for token, _ in queue.submit(name, tokens, n, caller=caller)]


@pytest.mark.parametrize("wrong_from", [None, 0, 1])
def test_a_queue_on_a_drafting_line_writes_what_the_line_writes_alone_and_a_later_turn_drafts_at_once(wrong_from):
    line, back, _ = drafting_line(wrong_from)
    queue = JobQueue(HelpTheWaiting(), line, 2, keep=4, keep_least=1, drafts=COSTS)
    first = answer(queue, "turn-1", PROMPT, 10)
    assert first == own_next(PROMPT, 10)
    for _ in range(500):  # its answer is read to the end before the turn is kept: the next must find it kept
        if queue.idle():
            break
        time.sleep(0.01)
    assert queue.idle()
    # The next turn begins with all of the first and its answer, and goes on from what the line kept of the first:
    # had the line kept a draft that did not hold where the text has another token, it would write something else.
    again = [*PROMPT, *first, 42, 43]
    before = len(back.pass_log)
    second = answer(queue, "turn-2", again, 10)
    assert second == own_next(again, 10)
    assert queue.began["carried on"] == 1
    assert every_pass_reached_the_layer(back)
    if wrong_from is None:
        # Drafts were checked from the second turn's first written pass on: it took fewer passes than tokens.
        assert len(back.pass_log) - before < 10


def test_a_queue_without_measured_costs_feeds_the_layer_and_drafts_nothing():
    line, back, _ = drafting_line()
    queue = JobQueue(HelpTheWaiting(), line, 2)
    assert answer(queue, "j", PROMPT, 8) == own_next(PROMPT, 8)
    assert every_pass_reached_the_layer(back) and all(draft == 0 for _, _, _, draft in back.pass_log)


def test_what_a_draft_costs_is_the_slope_of_the_pass_over_how_many_are_asked_for():
    from test_measure import Clock

    clock = Clock()
    back = FakeEngine(clock=clock, cost=lambda ref, n: 0.0)
    back.drafting = True
    run = back.run

    def slower_with_drafts(*args, **kwargs):
        clock.advance((10 + 2.5 * (kwargs.get("draft") or 0)) / 1000)
        return run(*args, **kwargs)

    back.run = slower_with_drafts
    front = DeviceAgent("a", FakeEngine(), 1000)
    front.assign([Slot("0", 1, None, frozenset({FRONT}))])
    last = DeviceAgent("b", back, 1000)
    last.assign([Slot("0", 1, None, frozenset({BACK}))])
    assert time_drafting(DraftingLine([(front, FRONT), (last, BACK)]), PROMPT, clock=clock) == pytest.approx(2.5)


# -- placed, measured and used by the front


def ticking():
    """A clock on which whatever is timed takes a millisecond, however many drafts it asks for: what a pass and a draft
    cost then comes out the same on a busy machine as on an idle one, and drafting is always worth it."""
    lock, now = threading.Lock(), [0.0]

    def clock():
        with lock:
            now[0] += 0.001
            return now[0]

    return clock


def placed(memory, gives_back=None):
    """A pool over devices of that much memory whose engines have the guessing layer (and take back so many guesses of
    a pass), looked at until what drafting costs is measured, if it is to be."""
    if not hasattr(ssl.SSLContext, "set_psk_server_callback"):
        pytest.skip("this Python cannot do pre-shared-key TLS")
    from fjotur.front import Pool
    from fjotur.transport import AgentServer, MeetingPoint

    secret = b"a secret only these tests know"
    point = MeetingPoint(secret)
    engines = {name: FakeEngine() for name in memory}
    for engine in engines.values():
        engine.drafting, engine.gives_back = True, gives_back  # (only a chunk that gives scores has the layer)
    servers = [AgentServer(DeviceAgent(name, engine, memory[name]), secret, allowed_weights={"m"}, join=point.address)
               for name, engine in engines.items()]
    pool = Pool("m", LAYERS, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                probe=2, peers=True, clock=ticking())

    def look():
        happened = pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 1) else None, "".join(memory))
        assert pool.made is not None, happened

    look()
    if pool.made.serving.drafts and pool.made.serving.draft_costs is None and pool.made.serving.draft_most:
        look()  # measured once the line stands and has no work

    def close():
        for server in servers:
            server.close()
        point.close()

    return pool, engines, close


# Neither holds the model whole with what a job remembers (about 300 together); each holds half of it.
CUT = {"a": 200, "b": 200}


@pytest.mark.parametrize("gives_back", [None, 2])
def test_a_cut_line_whose_last_device_drafts_is_measured_once_it_stands_and_its_jobs_drafted(gives_back):
    pool, engines, close = placed(CUT, gives_back)
    try:
        serving = pool.made.serving
        assert len(serving.plan.chosen.stages) == 2 and serving.drafts
        assert serving.draft_costs is not None and len(pool._drafting) == 1
        assert serving.draft_most == serving.draft_costs.most == (4 if gives_back is None else 2)  # no more than the line takes back
        last = engines[serving.plan.chosen.stages[-1].device]
        before = len(last.pass_log)
        got = [token for token, _ in pool.submit("j", PROMPT, 12)]
        assert got == own_next(PROMPT, 12)
        mine = [entry for entry in last.pass_log[before:] if entry[1] != "time-checking"]
        assert mine and all(given and draft is not None for _, _, given, draft in mine)
        assert any(draft for _, _, _, draft in mine) and len(mine) < 12  # drafts were asked for, and kept
    finally:
        close()


def test_a_line_that_takes_back_no_guesses_feeds_its_layer_is_not_measured_and_drafts_nothing():
    pool, engines, close = placed(CUT, gives_back=0)
    try:
        serving = pool.made.serving
        assert serving.drafts and serving.draft_most == 0 and serving.draft_costs is None and pool._drafting == {}
        assert any("nothing is drafted" in line for line in pool.made.rests_on)
        last = engines[serving.plan.chosen.stages[-1].device]
        assert [token for token, _ in pool.submit("j", PROMPT, 12)] == own_next(PROMPT, 12)
        assert all(given and draft == 0 for _, job, given, draft in last.pass_log if job == "j")
    finally:
        close()


def test_a_model_whole_on_one_device_is_not_a_drafting_line():
    pool, engines, close = placed({"a": 1000, "b": 1000})
    try:
        assert len(pool.made.serving.plan.chosen.stages) == 1 and not pool.made.serving.drafts and pool._drafting == {}
    finally:
        close()


def test_guesses_after_one_that_would_end_the_writing_are_not_read():
    line, _, _ = drafting_line()
    front, sent = line[0][0], []
    run = front.run

    def recording(*args, **kwargs):
        sent.append(list(kwargs["tokens"]))
        return run(*args, **kwargs)

    front.run = recording
    end = own_next(PROMPT, 6)[1]
    written = [t for t, _ in guess_ahead(list(line), None, "j", PROMPT, 9, most=4, stop={end},
                                         otherwise=lambda text, k: own_next(text, k))]
    assert written == own_next(PROMPT, 2)
    # One pass reads the prompt and the guesses up to the one that ends the writing (of the four asked for), which
    # holds: nothing after it was read.
    assert len(sent) == 1 and sent[0] == [*PROMPT, *own_next(PROMPT, 2)][: len(sent[0])]
    assert sent[0][-1] == end


def test_no_draft_is_asked_that_no_pass_could_check():
    line, back, _ = drafting_line()
    for n in range(1, 8):
        before = len(getattr(back, "pass_log", []))
        list(guess_ahead(line, None, f"j{n}", PROMPT, n, most=4, drafting=True, pass_ms={k: 10.0 for k in range(5)}))
        asked = [draft for ref, job, _, draft in back.pass_log[before:] if ref == BACK and job == f"j{n}"]
        # A pass writes at least one token, and the next at least one after its drafts: with two tokens or fewer left,
        # a draft could save no pass.
        assert asked[0] == max(0, min(4, n - 2)) and all(draft <= max(0, n - 2) for draft in asked)
