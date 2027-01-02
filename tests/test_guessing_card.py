"""The layer a model carries for guessing at tokens to come, on a card's core: what enters it, the streams a pass
leaves beside its scores, a job marked and put back, and a job's guesses kept in step with the model's text
(``fjotur.engines.whole.drafts``), each set against the processor's core, number for number; and the engine
drafting by it on the chunk that gives scores. The card's core runs wherever PyTorch does, so here it is on the
processor: its passes computed step by step, kept at fixed sizes, and kept so that each is played into the memory it
first gave (as a card's recording plays into its own)."""

import math
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "reference"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import kernels_on_a_processor  # noqa: E402
from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.whole import card, drafts  # noqa: E402
from fjotur.engines.whole import forward as core  # noqa: E402
from fjotur.engines.whole.engine import GUESSING, WholeEngine, guessing_beside  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402
from test_guessing_core import a_job_alike, left_by, lib, opened, written  # noqa: E402, F401
from test_guessing_engine import NAME, PASSES, ROOM, WHOLE, after, guessed_and_checked, its_own, parts  # noqa: E402, F401
from test_integer_forward import its_tokens  # noqa: E402


def into_what_it_first_gave(compute):
    """A pass "kept" as a card's recording keeps it in one respect more than ``card.computed_again``: every time it
    is played, what it gives lies in the same memory, written over. Whatever holds on to what a pass gave without
    taking a copy of its own reads the next pass's numbers."""
    out = compute()

    def play():
        out.copy_(compute())
        return out

    return play, 0, 0


HOWS = {"step by step": None, "passes kept": card.computed_again, "passes played into the same memory": into_what_it_first_gave}
# On a machine with a card, on it as well: its passes recorded and played back, and step by step.
ON_A_CARD = {"on a card, passes recorded": {}, "on a card, stepwise": {"kept": None}} if torch.cuda.is_available() else {}
WAYS = [*HOWS, *ON_A_CARD]


def a_card(how):
    """A card's core on this processor, what jobs remember read and written where it lies by the card's own
    kernels (their text compiled for the processor): the model has layers that keep a matrix, which go by them.
    Or the core of the card this machine has."""
    if how in ON_A_CARD:
        return card.Card("cuda", **ON_A_CARD[how])
    return card.Card("cpu", kept=HOWS[how], own=kernels_on_a_processor.here(torch))


def on_a_card(how, trunk, arrays, gives_back=4):
    """The model on a card's core with the layers after the one a table is read before (that one is a processor's),
    and its layer for guessing opened beside it, every piece held; where the model's own layers begin."""
    made = a_card(how)
    model = made.open(trunk)
    layer = made.guessing(arrays, model, trunk)
    first = model.table_before[0] + 1 if model.table_before else 0
    for piece in (*range(first, model.layers), "table", "scores"):
        model.hold(piece)
    for piece in GUESSING:
        layer.hold(piece)
    model.gives_back = layer.gives_back = gives_back
    return model, layer, first


@pytest.mark.parametrize("how", WAYS)
def test_what_enters_the_layer_on_a_cards_core_is_what_enters_it_on_the_processors(lib, written, how):  # noqa: F811
    """A token's row of the model's table and the streams before it, several positions and one, the model's streams
    and the layer's own: the processor's numbers. The table is the model's, read where the model holds it; what is
    no token, a stream past its limit, or asked with nothing held is refused in words."""
    trunk, reference, arrays, _ = written
    its = opened(lib, trunk, arrays)
    model, on, _ = on_a_card(how, trunk, arrays)
    text = its_tokens(48, 4)
    streams = left_by(reference, text)
    before = np.concatenate([np.zeros((1, its.stream_width), dtype=np.int32), streams[:-1]])
    for some in (slice(0, 48), slice(0, 1), slice(17, 18), slice(5, 9)):
        for own in (False, True):
            got = on.enter(text[some], before[some], own=own)
            assert got.dtype == np.int32 and np.array_equal(got, its.enter(text[some], before[some], own=own))
    # what stands under the root of the layer's own streams is not what stands under the model's: each is read by its own
    floors = np.array(arrays["enter.floor"]).copy()
    under = int(floors[1][0]) + (1 << 30)
    floors[2] = (under, math.isqrt(under - 1) + 1)  # (a number with its root rounded up: the pair the steps take)
    told = {**arrays, "enter.floor": floors}
    theirs, (_, mine, _) = opened(lib, trunk, told), on_a_card(how, trunk, told)
    faint = before // 4096  # (streams small enough for what stands beside their squares to show)
    assert np.array_equal(mine.enter(text, faint, own=True), theirs.enter(text, faint, own=True))
    assert not np.array_equal(theirs.enter(text, faint, own=True), its.enter(text, faint, own=True)), "(a number that shows)"
    assert np.array_equal(mine.enter(text, faint), its.enter(text, faint))
    with pytest.raises(ValueError, match="not a token, or a stream past its limit"):
        on.enter([on.vocab], before[:1])
    with pytest.raises(ValueError, match="not a token, or a stream past its limit"):
        on.enter(text[:1], before[:1].astype(np.int64) + (1 << 40))
    assert on.held("table") == 0 and on.room_for("table") == 0, "the table is the model's"
    assert on.kept["scores"]["head"].get("runs", on.kept["scores"]["head"].get("w", on.kept["scores"]["head"].get("bytes"))) is not None
    shared = {id(value) for value in model._tensors(model.kept["scores"])}
    assert any(id(value) in shared for value in on._tensors(on.kept["scores"]["head"])), "the weights the scores are taken against are the model's"
    assert all(on.held(piece) <= on.room_for(piece) for piece in GUESSING) and on.held("entering") > 0
    on.let_go("entering")
    with pytest.raises(ValueError, match="nothing enters this as a layer for guessing"):
        on.enter(text[:1], before[:1])
    with pytest.raises(ValueError, match="nothing enters this as a layer for guessing"):
        model.enter(text[:1], before[:1])
    with pytest.raises(ValueError, match="nothing enters a model as a layer for guessing"):
        model.hold("entering")
    fresh = a_card(how)
    alone = fresh.open(trunk)
    passes = alone.passes_to_come()
    theirs = fresh.guessing(arrays, alone, trunk)
    assert alone.passes_to_come() == passes + theirs.passes_to_come() > passes, "the model says its passes with its layer's: both are kept on the card"
    assert fresh.passes_said >= alone.passes_to_come()
    with pytest.raises(ValueError, match="the model this layer is of does not hold its token table"):
        theirs.hold("table")
    with pytest.raises(ValueError, match="no layer for guessing"):
        fresh.guessing(trunk, alone, trunk)


@pytest.mark.parametrize("how", WAYS)
def test_a_cards_pass_that_ends_the_model_leaves_its_streams_beside_the_scores(lib, written, how):  # noqa: F811
    """The model's pass on a card gives the streams its last layer left beside its scores, where asked: the
    processor's, with the tokens and scores the same pass gives without them; in one pass, in a few positions after
    it, and after positions given back. A part that does not end the model is not asked for both."""
    trunk, _, arrays, _ = written
    theirs = core.Whole(trunk, lib, 1)
    model, _, first = on_a_card(how, trunk, arrays)
    text = its_tokens(44, 7)
    front = theirs.job(64, 0, first, gives_scores=False)
    hidden = theirs.part(front, tokens=text)
    mine, plain, want = (of.job(64, first, None, reads_tokens=False) for of in (model, model, theirs))
    chosen, rows, left = theirs.part(want, hidden=hidden[:30], wanted=4, scores=True, left=True)
    got, its_rows, its_left = model.part(mine, hidden=hidden[:30], wanted=4, scores=True, left=True)
    assert got == chosen and np.array_equal(rows, its_rows) and np.array_equal(left, its_left) and its_left.dtype == np.int32
    assert model.part(plain, hidden=hidden[:30], wanted=4, scores=True)[0] == chosen
    # a few positions read to be taken back, two of them given back, and read on: the streams of the positions read each time
    for start, stop, back in ((30, 34, 2), (32, 37, 0), (37, 38, 0), (38, 44, 5)):
        asked = {"hidden": hidden[start:stop], "wanted": stop - start, "left": True, "to_take_back": stop - start - 1}
        (chosen, left), (got, its_left) = theirs.part(want, **asked), model.part(mine, **asked)
        assert got == chosen and np.array_equal(left, its_left) and len(its_left) == stop - start
        for job in (want, mine):
            job.take_back(back)
    none, left = model.part(mine, hidden=hidden[39:41], wanted=0, left=True)
    assert none == [] and np.array_equal(left, theirs.part(want, hidden=hidden[39:41], wanted=0, left=True)[1])
    part = model.job(64, first, model.layers, reads_tokens=False, gives_scores=False)
    with pytest.raises(ValueError, match="the stream is given beside the scores where the part ends the model"):
        model.part(part, hidden=hidden[:4], left=True)


@pytest.mark.parametrize("how", WAYS)
def test_the_layer_on_a_cards_core_reads_guesses_and_is_marked_as_on_the_processors(lib, written, how):  # noqa: F811
    """Handed what enters it, the layer's pass on a card leaves the processor's streams and gives its scores, and
    its guesses further on are the processor's. A job marked before its guesses and put back there stands as one
    that never guessed, though a pass kept positions to give back since; it then gives its last positions back as
    before. A job comes to stand as another, and gives positions back as that one does."""
    trunk, reference, arrays, _ = written
    its = opened(lib, trunk, arrays)
    _, on, _ = on_a_card(how, trunk, arrays)
    text = its_tokens(48, 4)
    streams = left_by(reference, text)
    before = np.concatenate([np.zeros((1, its.stream_width), dtype=np.int32), streams[:-1]])
    entering = its.enter(text, before)
    theirs, mine, untouched = its.job(64, reads_tokens=False), on.job(64, reads_tokens=False), on.job(64, reads_tokens=False)
    asked = {"hidden": entering, "wanted": len(text), "scores": True, "left": True, "to_take_back": 6}
    (best, scores, after_), (got, rows, left) = its.part(theirs, **asked), on.part(mine, **asked)
    assert got == best and np.array_equal(rows, scores) and np.array_equal(left, after_)
    on.part(untouched, hidden=entering, wanted=0, to_take_back=6)
    a_job_alike(mine, theirs)
    mark = mine.marked()
    assert mine.mark_takes(mark) > 0
    token, own = best[-1], after_[-1]
    for _ in range(3):  # guesses on, each read by the layer's own streams
        entered = its.enter([token], own, own=True)
        ((token,), want, own), ((guessed,), rows, mine_own) = its.part(theirs, hidden=entered, wanted=1, scores=True, left=True), on.part(mine, hidden=entered, wanted=1, scores=True, left=True)
        assert guessed == token and np.array_equal(rows, want) and np.array_equal(mine_own, own)
        own = own[0]
    assert mine.read == len(text) + 3
    on.part(mine, hidden=its.enter([9, 20, 31, 7, 44], after_[:5], own=True), wanted=0, to_take_back=5)  # (a pass kept since: what the job kept of the marked one is written over)
    mine.back_to(mark)
    a_job_alike(mine, untouched)
    for back in (3, 2):  # ... and its last pass's positions are given back as that pass kept them
        for job in (mine, untouched):
            job.take_back(back)
        a_job_alike(mine, untouched)
        for job in (mine, untouched):
            on.part(job, hidden=entering[-back:], wanted=0, to_take_back=6)
        a_job_alike(mine, untouched)
    # a job marked while positions it kept of its last pass are still to be read again: put back there, it reads them again
    for job in (mine, untouched):
        on.part(job, hidden=entering[46:48], wanted=0)  # (read on: nothing is given back of this pass)
        job.take_back(job.read)
        on.part(job, hidden=entering[:9], wanted=0, to_take_back=6)
        job.take_back(2)
    assert mine.owed() is not None and len(mine.owed()) == 7
    owing = mine.marked()
    on.part(mine, hidden=entering[7:21], wanted=0)
    mine.back_to(owing)
    assert len(mine.owed()) == 7
    for job in (mine, untouched):
        on.part(job, hidden=entering[7:48], wanted=0, to_take_back=6)
    a_job_alike(mine, untouched)
    # one job comes to stand as another: a fresh one, and one that stood elsewhere with more kept
    other, never = on.job(64, reads_tokens=False), on.job(64, reads_tokens=False)
    on.part(other, hidden=entering[:17], wanted=0, to_take_back=9)
    for copy, backs in ((other, (2, 1)), (never, (1, 1))):  # (the last pass of the one they come to stand as was of two positions, then of one)
        copy.stands_as(mine)
        a_job_alike(copy, mine)
        for back in backs:
            for job in (copy, mine):
                job.take_back(back)
                on.part(job, hidden=entering[48 - back:48], wanted=0, to_take_back=6)
            a_job_alike(copy, mine)
    with pytest.raises(ValueError, match="of the same part and with the same room"):
        on.job(48, reads_tokens=False).stands_as(mine)


def both(mine, theirs, call, *given, **more):
    """The same asked of a job's guessing on a card's core and on the processor's: the same answer, and both stand alike."""
    got, want = getattr(mine, call)(*given, **more), getattr(theirs, call)(*given, **more)
    assert got == want, call
    assert (mine.text, mine.ahead, mine.lost, mine.drafted_after) == (theirs.text, theirs.ahead, theirs.lost, theirs.drafted_after)
    return got


@pytest.mark.parametrize("how", WAYS)
def test_a_jobs_guesses_on_a_cards_core_are_the_processors_whatever_was_guessed_and_taken_back(lib, written, how):  # noqa: F811
    """A job's guessing by the layer on a card, through what a line that guesses and checks does to it: a prompt,
    guesses that hold and that do not, a text taken back within what the last pass kept and past it, a job forked,
    a text as long as its room. After each, the tokens guessed, how sure of each and where the job stands are the
    processor's; and in the end what the layer's job remembers is the same numbers."""
    trunk, reference, arrays, _ = written
    its = opened(lib, trunk, arrays)
    its.gives_back = 4  # (as few as the card is here set to give back)
    _, on, _ = on_a_card(how, trunk, arrays)
    text = its_tokens(80, 6)

    def read(mine, theirs, so_far, tokens, upto, chosen, **more):
        """The model, having read ``so_far``, read ``tokens`` after it, of which the first ``upto`` are the text."""
        return both(mine, theirs, "follow", len(so_far), tokens, left_by(reference, [*so_far, *tokens])[-len(tokens):], upto, chosen, **more)

    mine, theirs = drafts.Drafting(on, ROOM), drafts.Drafting(its, ROOM)
    assert (mine.gives_back, mine.kept) == (theirs.gives_back, theirs.kept) == (4, 5)
    so_far = text[:30]
    assert read(mine, theirs, [], so_far, 30, 5)
    first = both(mine, theirs, "drafts", 3)
    assert len(first[0]) == 3 and both(mine, theirs, "drafts", 3) == first, "asked again, the same"
    # the token chosen and two guesses, of which the first held: the text is two positions longer
    assert read(mine, theirs, so_far, [5, first[0][0], 99], 2, 7)
    so_far = [*so_far, 5, first[0][0]]
    both(mine, theirs, "drafts", 4)
    # ... and three guesses that all held
    assert read(mine, theirs, so_far, [7, 11, 12, 13], 4, 14)
    both(mine, theirs, "drafts", 3)
    # the model taken back two of those positions and reading others there: within what the layer's last pass kept
    so_far = [*so_far, 7, 11]
    assert read(mine, theirs, so_far, [60, 61], 2, 62)
    so_far = [*so_far, 60, 61]
    sure = both(mine, theirs, "drafts", 3)[1]
    # guesses of which none held
    assert read(mine, theirs, so_far, [62, 70, 71, 72], 1, 63)
    so_far = [*so_far, 62]
    assert both(mine, theirs, "drafts", 3, sure_above=min(sure) + 1) is not None and both(mine, theirs, "drafts", 0) == ([], [])
    # a pass whose position ahead is not scored: nothing is drafted after it; then one again
    assert read(mine, theirs, so_far, [63], 1, 64, scored=False) and both(mine, theirs, "drafts", 3) == ([], [])
    so_far = [*so_far, 63]
    assert read(mine, theirs, so_far, [64], 1, 65)
    so_far = [*so_far, 64]
    both(mine, theirs, "drafts", 2)
    # a job forked: the copy drafts as the one it was copied from, and each then goes its own way
    forked, their_fork = mine.copied(), theirs.copied()
    assert forked.job is not mine.job and both(forked, their_fork, "drafts", 3) == both(mine, theirs, "drafts", 3)
    assert read(forked, their_fork, so_far, [65, 50], 2, 51) and read(mine, theirs, so_far, [65], 1, 43)
    both(forked, their_fork, "drafts", 3)
    both(mine, theirs, "drafts", 3)
    a_job_alike(forked.job, their_fork.job)
    a_job_alike(mine.job, theirs.job)
    assert read(forked, their_fork, [*so_far, 65, 50], [51], 1, 52)
    both(forked, their_fork, "drafts", 2)
    # further back than was kept: it cannot follow, and guesses nothing until the text is read from the start again
    assert not read(mine, theirs, so_far[:20], [8], 1, 9) and mine.lost and both(mine, theirs, "drafts", 3) == ([], [])
    assert not read(mine, theirs, [*so_far[:20], 8], [9], 1, 10)
    assert read(mine, theirs, [], text[:9], 9, 4) and not mine.lost
    both(mine, theirs, "drafts", 3)
    a_job_alike(mine.job, theirs.job)
    # a text as long as there is room for: nothing is read ahead, and nothing guessed; one short of it, one guess
    full, their_full = drafts.Drafting(on, 12), drafts.Drafting(its, 12)
    assert not read(full, their_full, [], text[:12], 12, 5) and not full.lost and both(full, their_full, "drafts", 3) == ([], [])
    near, their_near = drafts.Drafting(on, 12), drafts.Drafting(its, 12)
    assert read(near, their_near, [], text[:10], 10, 5) and len(both(near, their_near, "drafts", 5)[0]) == 2
    # what it takes of memory at most is said from the layer alone, with no job made for it
    a_position, besides = drafts.remembered(on)
    job = forked.job
    of_positions = sum(kept.numel() * kept.element_size() for pair in job.kept for kept in pair) + sum(kept.numel() * kept.element_size() for kept in job.chosen[:1])
    assert a_position * ROOM <= of_positions <= a_position * (ROOM + 4) + 64, "a position's keys and values, and its share of its group's key (one place more is kept)"
    assert 0 < forked.nbytes - of_positions <= besides and near.nbytes > near.job.nbytes


@pytest.fixture
def served(written, tmp_path):  # noqa: F811
    """The model's file of whole numbers with its layer's beside it, and what makes engines over them."""
    trunk, _, arrays, _ = written
    np.savez(tmp_path / "model.npz", **trunk)
    np.savez(guessing_beside(tmp_path / "model.npz"), **arrays)
    (tmp_path / "alone").mkdir()
    np.savez(tmp_path / "alone" / "model.npz", **trunk)
    engines = []

    def engine(made, alone=False, **more):
        """``alone``: over the model's file with no layer's beside it."""
        at = tmp_path / "alone" / "model.npz" if alone else tmp_path / "model.npz"
        engines.append(WholeEngine(lambda name: at, made, room=ROOM, guesses=None, **more))
        return engines[-1]

    yield engine
    for one in engines:
        one.close()


class Line:
    """Two engines as one, each asked for the chunk it holds: the chunk that reads tokens on one device, the one that
    gives scores on another, as a line over two devices has them."""

    def __init__(self, front, scoring):
        self.of = dict((front, scoring))

    def run(self, ref, job, **asked):
        return self.of[ref].run(ref, job, **asked)


@pytest.mark.parametrize("how", WAYS)
def test_the_engine_drafts_on_a_cards_core_what_it_drafts_on_the_processors(served, after, monkeypatch, how):  # noqa: F811
    """The chunk that gives scores on a card's core that gives positions back, handed the hidden state of a chunk on
    the processor's and the pass's tokens: through passes that guess and check, what is written is what a token at
    a time writes, and the drafts after each pass are the layer's guesses on the processor's core, as sure. Its
    memory is counted with the chunk's, a job forked drafts as the one it was forked from, and unloaded nothing
    stays. On a card's core that gives nothing back (as it does until it has been seen to on a card), no layer is
    opened: the chunk drafts nothing, is served as ever, and takes what it takes where no layer's file lies."""
    front, scoring = parts()
    on_processor = served(Processor((1, 1), laid=None))
    for ref in (WHOLE, front):
        on_processor.load(ref)
    prompt = its_tokens(18, 4)
    truth = its_own(on_processor, prompt, 28)

    without = served(a_card(how))
    assert without.bytes_together([scoring]) > 0 and without.load(scoring) > 0 and not without.guesses_itself(scoring)
    assert without.guessing_bytes(scoring) == (0, 0)
    alone = served(a_card(how), alone=True)
    assert alone.bytes_together([scoring]) == without.bytes_together([scoring]) and alone.load(scoring) == without.used_bytes()
    for engine in (without, alone):  # nothing of the layer was opened, and the model counts no passes of one
        (model,) = engine._models.values()
        assert model.layer is None and model.whole.guessed_by is None
    (model,), (bare,) = without._models.values(), alone._models.values()
    assert model.whole.passes_to_come() == bare.whole.passes_to_come()
    hidden = on_processor.run(front, "plain", tokens=prompt).hidden
    assert without.run(scoring, "plain", hidden=hidden).tokens[0] == truth[0]
    with pytest.raises(EngineError, match="asked for drafts of a chunk with no layer for guessing"):
        without.run(scoring, "plain", tokens=[5], hidden=on_processor.run(front, "plain", tokens=[5]).hidden, draft=1)

    monkeypatch.setattr(card.OnCard, "gives_back", 4, raising=False)
    engine = served(a_card(how))
    said = engine.bytes_together([scoring])
    assert said > without.bytes_together([scoring]), "the layer's own numbers, and the table it reads"
    assert engine.load(scoring) == engine.used_bytes() <= said and engine.guesses_itself(scoring)
    assert engine.given_back(scoring) == 4
    text, feed, back = guessed_and_checked(Line((front, on_processor), (scoring, engine)), prompt, truth, PASSES, after, through=(front, scoring))
    a_position, besides = engine.guessing_bytes(scoring)
    spent = engine.job_bytes(scoring, "j") - engine._chunks[scoring].jobs["j"].nbytes
    assert a_position > 0 and 0 < spent <= a_position * (ROOM + 4) + 64 + besides
    # a job forked where the first stands drafts as it does
    hidden = on_processor.run(front, "j", tokens=feed, rewind=back).hidden
    out = engine.run(scoring, "j", tokens=feed, hidden=hidden, rewind=back, draft=2)
    assert (out.drafts, out.sure) == after([*text, *feed], out.tokens[0], 2) and out.drafted_after == len(text) + 2
    for of in (on_processor, engine):
        of.fork(front if of is on_processor else scoring, "j", "fork")
    more = [out.tokens[0], *out.drafts]
    for job in ("j", "fork"):
        hidden = on_processor.run(front, job, tokens=more, last=len(more)).hidden
        again = engine.run(scoring, job, tokens=more, hidden=hidden, last=len(more), draft=2)
        held = 0
        while held < len(more) - 1 and again.tokens[held] == more[held + 1]:
            held += 1
        assert again.tokens[held] == truth[len(text) - len(prompt) + 2 + held], "what is written is what a token at a time writes"
        assert (again.drafts, again.sure) == after([*text, *feed, *more[:held + 1]], again.tokens[held], 2)
    engine.unload(scoring)
    assert engine.used_bytes() == 0
