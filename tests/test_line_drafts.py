"""A line whose last chunk has the model's own guessing layer: the tokens of every pass reach it, and only it, and
the drafts it gives come back; where a device on the way does not take them, nothing of them is sent."""

import ssl

import pytest
from fake_engine import LAYERS, FakeEngine, choice

from fjotur import wire
from fjotur.agent import DeviceAgent
from fjotur.capability import Capabilities, Source, Timing, dumps, loads
from fjotur.contract import ChunkRef, Output, Part, Slot
from fjotur.coordinate import one_pass
from fjotur.measure import time_layers
from fjotur.place import ModelFacts, Stage, _needs
from fjotur.transport import DEVICE_OPS, TAKES_DRAFT

FRONT = ChunkRef("m", Part(0, 2, True, False))
MIDDLE = ChunkRef("m", Part(2, 3, False, False))
BACK = ChunkRef("m", Part(3, None, False, True))
WHOLE = ChunkRef("m")
PROMPT = [5, 6, 7]


def drafting_engine(wrong_from=None):
    engine = FakeEngine()
    engine.drafting, engine.drafts_wrong_from = True, wrong_from
    return engine


def agent(name, ref, engine=None):
    device = DeviceAgent(name, engine or FakeEngine(), 1000)
    device.assign([Slot("0", 4, None, frozenset({ref}))])
    return device


def own_next(text, n):
    """The fake model's next ``n`` tokens after ``text``, each read before the next."""
    text, out = list(text), []
    for _ in range(n):
        out.append(choice(text))
        text.append(out[-1])
    return out


def test_the_last_chunk_alone_is_given_the_tokens_and_drafts_from_the_token_it_chose():
    back = drafting_engine()
    line = [(agent("a", FRONT), FRONT), (agent("b", MIDDLE), MIDDLE), (agent("c", BACK, back), BACK)]
    out = one_pass(line, "j", PROMPT, draft=3)
    chosen = out.tokens[0]
    assert chosen == choice(PROMPT)
    # The job stands after the prompt and the token this pass chose: the drafts are its own next three.
    assert out.drafted_after == len(PROMPT) + 1 and out.drafts == tuple(own_next([*PROMPT, chosen], 3))
    assert len(out.sure) == 3
    # The middle chunk was not given the tokens (the fake refuses them beside a hidden state, as the engines that
    # take one or the other do); the last one was, with the drafts asked of it.
    assert back.pass_log == [(BACK, "j", True, 3)]

    # Checking those drafts in the next pass keeps all of them, and the drafts after that follow the last one.
    given = list(out.drafts)
    again = one_pass(line, "j", [chosen, *given], last=len(given) + 1, at=out.read, draft=2)
    assert list(again.tokens[:-1]) == given
    assert again.drafted_after == out.drafted_after + len(given) + 1
    assert again.drafts == tuple(own_next([*PROMPT, chosen, *given, again.tokens[-1]], 2))


def test_drafts_follow_the_last_guess_that_held_when_the_rest_did_not():
    back = drafting_engine(wrong_from=1)  # the first draft is right, the second and third are not
    line = [(agent("a", FRONT), FRONT), (agent("c", BACK, back), BACK)]
    out = one_pass(line, "j", PROMPT, draft=3)
    first, given = out.tokens[0], list(out.drafts)
    again = one_pass(line, "j", [first, *given], last=4, at=out.read, draft=2)
    assert again.tokens[0] == given[0] and again.tokens[1] != given[1]  # one guess held
    # Where the job stands once the line takes back the two that did not hold and reads the token it chose instead.
    stands = out.read + 1 + 1 + 1
    assert again.drafted_after == stands


def test_a_line_not_asked_for_drafts_gives_no_tokens_beside_the_hidden_state():
    back = drafting_engine()
    line = [(agent("a", FRONT), FRONT), (agent("c", BACK, back), BACK)]
    out = one_pass(line, "j", PROMPT)
    assert out.drafted_after is None and out.drafts == ()
    assert back.pass_log == [(BACK, "j", False, None)]


def test_drafts_are_not_asked_of_a_chunk_with_no_guessing_layer():
    plain = FakeEngine()
    line = [(agent("a", FRONT), FRONT), (agent("c", BACK, plain), BACK)]
    out = one_pass(line, "j", PROMPT, draft=2)  # (the fake refuses drafts asked of a chunk without the layer)
    assert out.tokens == (choice(PROMPT),) and out.drafted_after is None
    assert plain.pass_log == [(BACK, "j", False, None)]


def test_a_whole_model_on_one_device_drafts_from_its_own_tokens():
    out = one_pass([(agent("a", WHOLE, drafting_engine()), WHOLE)], "j", PROMPT, draft=2)
    assert out.drafts == tuple(own_next([*PROMPT, out.tokens[0]], 2))


# -- over connections

if hasattr(ssl.SSLContext, "set_psk_server_callback"):
    from test_transport import Network

    NEW, OLDER = frozenset({*DEVICE_OPS, TAKES_DRAFT}), frozenset(DEVICE_OPS)  # what a device says it answers, as it says in its hello

    @pytest.fixture
    def net():
        network = Network()
        yield network
        network.close()

    def test_drafts_come_back_over_two_remote_devices(net):
        back = drafting_engine()
        x = net.device("x", BACK, engine=back)
        y = net.device("y", FRONT)
        x.ops = y.ops = NEW
        out = one_pass([(y, FRONT), (x, BACK)], "j", PROMPT, draft=2)
        assert out.drafts == tuple(own_next([*PROMPT, out.tokens[0]], 2)) and out.drafted_after == len(PROMPT) + 1
        assert back.pass_log == [(BACK, "j", True, 2)]

    def arrivals(net, name):
        """What each pass that reaches that device comes with: whether tokens came beside a hidden state, and draft.
        (What a device of an earlier release would be handed: it gives tokens that come with a hidden state to its
        engine, and refuses a draft.)"""
        device, seen = net.agents[name], []
        run = device.run

        def recording(*args, **kwargs):
            seen.append((kwargs.get("tokens") is not None and kwargs.get("hidden") is not None, "draft" in kwargs))
            return run(*args, **kwargs)

        device.run = recording
        return seen

    def test_where_a_device_on_the_way_does_not_take_drafts_nothing_of_them_is_sent(net):
        back = drafting_engine()
        x = net.device("x", BACK, engine=back)
        y = net.device("y", FRONT)
        y.ops, x.ops = NEW, OLDER  # x as a device of an earlier release says
        seen = arrivals(net, "x")
        out = one_pass([(y, FRONT), (x, BACK)], "j", PROMPT, draft=2)
        assert seen == [(False, False)]
        assert out.tokens == (choice(PROMPT),) and out.drafted_after is None
        assert back.pass_log == [(BACK, "j", False, None)]  # no tokens beside the hidden state either

    def test_an_in_process_device_heading_a_line_sends_no_tokens_on_to_one_that_does_not_take_drafts(net):
        back = drafting_engine()
        x = net.device("x", BACK, engine=back)
        x.ops = OLDER
        seen = arrivals(net, "x")
        out = one_pass([(agent("a", FRONT), FRONT), (x, BACK)], "j", PROMPT, draft=2)
        assert seen == [(False, False)]
        assert out.drafted_after is None and back.pass_log == [(BACK, "j", False, None)]


def test_drafts_on_the_wire_are_read_back_and_a_malformed_list_is_refused():
    out = Output(tokens=(4,), read=9, drafts=(1, 2), sure=(60000, 30000), drafted_after=10)
    assert wire.decode(wire.encode({"result": out}))["result"] == out
    plain = Output(tokens=(4,), read=9)
    framed = wire.encode({"result": plain})
    assert b"drafts" not in framed and wire.decode(framed)["result"] == plain
    said = {"$": "output", "hidden": None, "tokens": [4], "scores": None, "read": 9}
    for bad in ([[1, 2], [60000], 10], [[1, 2], [60000, 1], -1], [[1, "2"], [1, 1], 10], [[1], [1]]):
        with pytest.raises(wire.WireError):
            wire._unpack({**said, "drafts": bad}, b"")


def test_a_survey_says_the_last_chunk_drafts_and_what_its_layer_remembers():
    timing = time_layers(DeviceAgent("x", drafting_engine(), 1000), "m", LAYERS, layers=3)
    assert timing.drafts and (timing.draft_state_bytes, timing.draft_job_bytes) == (2, 10)
    plain = time_layers(DeviceAgent("x", FakeEngine(), 1000), "m", LAYERS, layers=3)
    assert not plain.drafts and (plain.draft_state_bytes, plain.draft_job_bytes) == (0, 0)


def test_what_the_guessing_layer_remembers_is_counted_on_the_last_stage_only_and_kept_in_the_file():
    plain = ModelFacts("m", 8, layer_bytes=100, table_bytes=0, head_bytes=0, tied=True, state_bytes=2, hidden_bytes=8)
    drafting = ModelFacts("m", 8, layer_bytes=100, table_bytes=0, head_bytes=0, tied=True, state_bytes=2, hidden_bytes=8,
                          drafts=True, draft_state_bytes=3, draft_job_bytes=50)
    middle, last = Stage("d", 2, 6), Stage("d", 4, 8)
    assert _needs(drafting, middle, 1000, 3) == _needs(plain, middle, 1000, 3)
    assert _needs(drafting, last, 1000, 3) - _needs(plain, last, 1000, 3) == (3 * 1000 + 50) * 3
    cap = Capabilities()
    cap.put_timing("d", drafting, Timing(1.0, 0.3, 0.1), Source("2026-12-08"))
    assert loads(dumps(cap)) == cap
    without = Capabilities()
    without.put_timing("d", plain, Timing(1.0, 0.3, 0.1), Source("2026-12-08"))
    assert "drafts" not in dumps(without)


# -- writing with the drafts as guesses


def plain_text(n):
    return own_next(PROMPT, n)


@pytest.mark.parametrize("wrong_from", [None, 0, 1, 2])
def test_writing_with_drafts_writes_what_the_line_writes_alone(wrong_from):
    from fjotur.coordinate import guess_ahead

    back = drafting_engine(wrong_from)
    line = [(agent("a", FRONT), FRONT), (agent("c", BACK, back), BACK)]
    kept_from = {}
    got = list(guess_ahead(line, None, "j", PROMPT, 20, most=3, drafting=True, kept_from=kept_from))
    assert [token for token, _ in got] == plain_text(20)
    passes = len(back.pass_log)
    if wrong_from == 0:  # never right: each pass checks a draft and keeps none, and every token takes a pass
        assert kept_from == {} and passes == 20
    else:
        assert kept_from["drafts"] == sum(kept for _, kept in got) > 0 and passes < 20
    if wrong_from is None:
        assert passes <= 20 // 4 + 1  # three drafts kept a pass, one token chosen
    assert all(given and draft is not None for _, _, given, draft in back.pass_log)  # every pass reaches the layer


def test_drafts_not_worth_checking_are_not_asked_for_but_every_pass_still_reaches_the_layer():
    from fjotur.coordinate import guess_ahead

    back = drafting_engine(wrong_from=0)
    line = [(agent("a", FRONT), FRONT), (agent("c", BACK, back), BACK)]
    pass_ms = {0: 10.0, 1: 11.0, 2: 12.0, 3: 13.0}
    got = list(guess_ahead(line, None, "j", PROMPT, 30, most=3, drafting=True, pass_ms=pass_ms, draft_ms=0.5))
    assert [token for token, _ in got] == plain_text(30)
    asked = [draft for _, _, _, draft in back.pass_log]
    assert asked[0] > 0 and asked[-1] == 0 and all(draft is not None for draft in asked)


def test_drafts_that_do_not_follow_where_the_job_stands_are_not_checked():
    from fjotur.coordinate import guess_ahead

    back = drafting_engine()
    run = back.run

    def off_by_one(*args, **kwargs):
        out = run(*args, **kwargs)
        return out if out.drafted_after is None else Output(out.hidden, out.tokens, out.scores, out.read, out.unmasked,
                                                             out.drafts, out.sure, out.drafted_after + 1)

    back.run = off_by_one
    line = [(agent("a", FRONT), FRONT), (agent("c", BACK, back), BACK)]
    kept_from = {}
    got = list(guess_ahead(line, None, "j", PROMPT, 10, most=3, drafting=True, kept_from=kept_from))
    assert [token for token, _ in got] == plain_text(10) and kept_from == {} and len(back.pass_log) == 10
