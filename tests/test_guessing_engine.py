"""The whole-number engine with a model's own layer for guessing at tokens to come: the chunk that gives scores
drafts by it (``Engine.run``'s ``draft``), what it drafts is what the layer guesses after the text as it stands
(``fjotur.engines.whole.drafts``, set against the reference in ``test_guessing_core.py``), its memory is counted
with the chunk's, and a job the layer could not follow has no drafts. Writing alone (``generate``), the engine
reads the layer's guesses itself, and writes what a token at a time writes."""

import dataclasses
import pathlib
import sys
import warnings

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "reference"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import guessing_layer_spec  # noqa: E402
from fjotur.contract import Array, ChunkRef, Part, Sampling  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.guessing import Costs, FromTheText  # noqa: E402
from fjotur.engines.whole import chance, drafts  # noqa: E402
from fjotur.engines.whole.engine import GUESSING, WholeEngine, guessing_beside  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402
from test_guessing_core import left_by, lib, opened, written  # noqa: E402, F401
from test_integer_forward import its_tokens  # noqa: E402

NAME = "a model"
WHOLE = ChunkRef(NAME, Part.whole())
ROOM = 64


def parts():
    """The model cut after its second layer (the first is before the layer it reads a table by its tokens before, which
    goes with them): the chunk that reads tokens, and the one that gives scores."""
    return (ChunkRef(NAME, Part(0, 2, reads_tokens=True, gives_scores=False)), ChunkRef(NAME, Part(2, None, reads_tokens=False, gives_scores=True)))


@pytest.fixture
def kept(written, tmp_path):  # noqa: F811
    """The model's file of whole numbers with its layer's beside it, and an engine on the processor's core over them."""
    trunk, reference, arrays, whole = written
    np.savez(tmp_path / "model.npz", **trunk)
    np.savez(guessing_beside(tmp_path / "model.npz"), **arrays)
    engines = []

    def engine(core=None, **more):
        more.setdefault("guesses", None)  # (nothing is looked up in the text, unless a test has it so)
        engines.append(WholeEngine(lambda name: tmp_path / "model.npz", core or Processor((1, 1), laid=None), room=ROOM, **more))
        return engines[-1]

    yield engine, tmp_path / "model.npz"
    for one in engines:
        one.close()


@pytest.fixture
def after(lib, written):  # noqa: F811
    """What the layer guesses after a text and the token chosen after it, read in one pass by a layer opened with
    tables of its own: the tokens, and how sure of each."""
    trunk, reference, arrays, _ = written
    its = opened(lib, trunk, arrays)

    def guessed(text, chosen, most, sure_above=0):
        one = drafts.Drafting(its, ROOM)
        assert one.follow(0, text, left_by(reference, text), len(text), chosen)
        tokens, sure = one.drafts(most, sure_above)
        return tuple(tokens), tuple(sure)

    return guessed


def its_own(engine, prompt, count, sampling=Sampling()):
    """The tokens the model writes after a prompt, one pass a token, on a job nobody drafts for."""
    out = engine.run(WHOLE, "alone", tokens=prompt, sampling=sampling)
    text = [out.tokens[0]]
    while len(text) < count:
        text.append(engine.run(WHOLE, "alone", tokens=text[-1:], sampling=sampling).tokens[0])
    engine.drop(WHOLE, "alone")
    return text


def guessed_and_checked(engine, prompt, truth, passes, after, draft=3, through=None):
    """A job written as a line that guesses and checks writes it: each pass reads the token chosen last and, after
    it, guesses at the ones to come (here the model's own next tokens, ``right`` of them, then ``wrong`` that are
    not), and takes back what did not hold with the next. After every pass the drafts are the layer's guesses
    after the text as it then stands, and they follow the position the job stands at once it reads the token
    chosen. ``through``: the chunk that reads tokens and the one that gives scores, where the model is cut."""
    job, text, feed, back, written_ = "j", list(prompt), list(prompt), 0, 0
    for right, wrong in passes:
        given = []  # (the first pass reads the prompt)
        if written_:
            given = [*truth[written_:written_ + right], *((token + 1) % 150 for token in truth[written_ + right:written_ + right + wrong])]
        k = len(given)
        if through is None:
            out = engine.run(WHOLE, job, tokens=feed + given, rewind=back, last=k + 1, draft=draft)
        else:
            front, scoring = through
            hidden = engine.run(front, job, tokens=feed + given, rewind=back, last=k + 1).hidden  # (told how many may be taken back, as a line tells it)
            out = engine.run(scoring, job, tokens=feed + given, hidden=hidden, rewind=back, last=k + 1, draft=draft)
        held = 0
        while held < k and out.tokens[held] == given[held]:
            held += 1
        assert held == (right if written_ else 0), "the guesses that are the model's own tokens hold, and no other"
        text = [*text, *(feed if written_ else []), *given[:held]]
        chosen = out.tokens[held]
        assert chosen == truth[written_ + held], "what is written is what a token at a time writes"
        back, feed, written_ = k - held, [chosen], written_ + held + 1
        at = out.read - back
        assert at == len(text)
        if draft:
            assert out.drafted_after == at + 1 and (out.drafts, out.sure) == after(text, chosen, draft)
        else:
            assert out.drafted_after is None and out.drafts == () and out.sure == ()
    return text, feed, back


PASSES = [(0, 0), (0, 0), (2, 0), (2, 1), (0, 2), (3, 0), (1, 2), (0, 0), (4, 0)]


def test_the_chunk_that_gives_scores_drafts_what_the_layer_guesses_after_the_text(kept, after):
    """On a model whole in one chunk, through passes that guess and check: guesses that hold, some of them, none,
    and none given. What the job writes is what it writes a token at a time; its drafts after each pass are the
    layer's guesses after the text as it stands with the token chosen, as sure; and they follow the position the
    job stands at once it has read that token. Nothing is asked of a chunk without the layer but in words."""
    engine, _ = kept
    engine = engine()
    assert not engine.guesses_itself(WHOLE), "not loaded: nothing drafts"
    engine.load(WHOLE)
    assert engine.guesses_itself(WHOLE)
    prompt = its_tokens(18, 4)
    truth = its_own(engine, prompt, 24)
    guessed_and_checked(engine, prompt, truth, PASSES, after)
    for wrong, said in (({"draft": -1}, "draft is a whole number from 0"), ({"draft": True}, "draft is a whole number"), ({"draft": 2.0}, "draft is a whole number"),
                        ({"draft": 1, "sure_above": (1 << chance.SURE) + 1}, "sure_above is a whole number from 0 to 65536"), ({"draft": 1, "sure_above": -1}, "sure_above")):
        read = engine.tokens_read(WHOLE, "j")
        with pytest.raises(EngineError, match=said):
            engine.run(WHOLE, "j", tokens=[5], **wrong)
        assert engine.tokens_read(WHOLE, "j") == read, "refused before anything of the job is touched"


def test_cut_before_the_chunk_that_gives_scores_the_drafts_are_the_same(kept, after, written):  # noqa: F811
    """The chunk that gives scores is handed the hidden state and, beside it, the pass's tokens: its drafts are those
    of the model whole in one chunk. The chunk that reads tokens has no such layer and is refused drafts; tokens
    that are not one to a position of the hidden state are refused before the job is touched."""
    engine, _ = kept
    engine = engine()
    front, scoring = parts()
    for ref in (WHOLE, front, scoring):
        engine.load(ref)
    assert engine.guesses_itself(scoring) and not engine.guesses_itself(front)
    prompt = its_tokens(18, 4)
    truth = its_own(engine, prompt, 24)
    text, feed, back = guessed_and_checked(engine, prompt, truth, PASSES, after, through=(front, scoring))
    with pytest.raises(EngineError, match="asked for drafts of a chunk with no layer for guessing"):
        engine.run(front, "j", tokens=[5], draft=1)
    hidden = engine.run(front, "j", tokens=feed, rewind=back).hidden
    with pytest.raises(EngineError, match="2 tokens came with a hidden state of 1 positions"):
        engine.run(scoring, "j", tokens=[*feed, 7], hidden=hidden, rewind=back, draft=1)
    assert engine.tokens_read(scoring, "j") == len(text) + back
    out = engine.run(scoring, "j", tokens=feed, hidden=hidden, rewind=back, draft=2)
    assert (out.drafts, out.sure) == after([*text, *feed], out.tokens[0], 2) and out.drafted_after == len(text) + 2


def test_drafts_stop_before_one_the_layer_is_not_sure_enough_of_and_none_are_asked_with_0(kept, after):
    """``sure_above`` ends the drafts before the first the layer is less sure of, and with all of them cut off
    nothing was drafted. ``draft`` 0 asks for none, and the layer still reads the pass: the next pass's drafts are
    those of a job that drafted all along."""
    engine, _ = kept
    engine = engine()
    engine.load(WHOLE)
    prompt = its_tokens(18, 4)
    out = engine.run(WHOLE, "j", tokens=prompt, draft=4)
    tokens, sure = after(prompt, out.tokens[0], 4)
    assert (out.drafts, out.sure) == (tokens, sure) and len(tokens) == 4
    least = sure.index(min(sure))
    cut = engine.run(WHOLE, "j", tokens=prompt, rewind=len(prompt), draft=4, sure_above=min(sure) + 1)
    assert cut.drafts == tokens[:least] and cut.sure == sure[:least] and cut.drafted_after == (len(prompt) + 1 if least else None)
    at_it = engine.run(WHOLE, "j", tokens=prompt, rewind=len(prompt), draft=4, sure_above=min(sure))
    assert at_it.drafts == tokens, "as sure as asked is sure enough"
    none = engine.run(WHOLE, "j", tokens=prompt, rewind=len(prompt), draft=4, sure_above=1 << chance.SURE)
    assert none.drafts == tokens[:next((at for at, how in enumerate(sure) if how < 1 << chance.SURE), 4)]
    quiet = engine.run(WHOLE, "j", tokens=prompt, rewind=len(prompt), draft=0)
    assert quiet.drafts == () and quiet.sure == () and quiet.drafted_after is None and quiet.tokens == out.tokens
    on = engine.run(WHOLE, "j", tokens=[quiet.tokens[0]], draft=2)
    assert (on.drafts, on.sure) == after([*prompt, quiet.tokens[0]], on.tokens[0], 2) and on.drafted_after == len(prompt) + 2


def test_how_many_drafts_and_how_sure_are_whole_numbers_and_a_pass_refused_for_them_leaves_the_job_as_it_stood(kept):
    engine, _ = kept
    engine = engine()
    engine.load(WHOLE)
    prompt = its_tokens(18, 4)
    for job in ("asked", "never asked"):
        first = engine.run(WHOLE, job, tokens=prompt, draft=4)
    for draft in (-1, -(2**40), True, False, 1.5, -0.5, "1", [1], {"a": 1}):
        with pytest.raises(EngineError, match="draft is a whole number from 0"):
            engine.run(WHOLE, "asked", tokens=prompt, rewind=len(prompt), draft=draft)
    for sure_above in (-1, -(2**40), (1 << chance.SURE) + 1, 2**40, 2**63, True, False, 1.5, "1", None, [1]):
        with pytest.raises(EngineError, match="sure_above is a whole number from 0"):
            engine.run(WHOLE, "asked", tokens=prompt, rewind=len(prompt), draft=4, sure_above=sure_above)
    for more_than_there_is_room_for in (ROOM, 2**31, 2**40, 2**63):  # (asked for: given as many as the job has room to read)
        many = engine.run(WHOLE, "asked", tokens=prompt, rewind=len(prompt), draft=more_than_there_is_room_for)
        assert many.tokens == first.tokens and len(many.drafts) <= ROOM - len(prompt)
    assert engine.tokens_read(WHOLE, "asked") == len(prompt)
    after_it = [engine.run(WHOLE, job, tokens=[first.tokens[0]], draft=3) for job in ("asked", "never asked")]
    assert (after_it[0].tokens, after_it[0].drafts, after_it[0].sure) == (after_it[1].tokens, after_it[1].drafts, after_it[1].sure)


def test_a_state_that_is_refused_leaves_the_job_its_drafts(kept):
    """What is refused changes nothing of the job, what its layer for guessing remembers of it included: its next
    pass drafts what the pass of a job never handed a state drafts."""
    engine, _ = kept
    engine = engine()
    engine.load(WHOLE)
    prompt = its_tokens(18, 4)
    for job in ("handed", "never handed"):
        first = engine.run(WHOLE, job, tokens=prompt, draft=4)
    assert len(first.drafts) == 4
    state = engine.export_state(WHOLE, "handed")
    for wrong, said in ((dict(tokens_read=-1), "not a number of tokens"), (dict(tokens_read=ROOM + 1), "there is room for"), (dict(weights="another model"), "different model chunk"),
                        (dict(layers={}), "lacks layers"), (dict(written=(0, (10**9,))), "not a token of this model"), (dict(written=(ROOM + 1, ())), "tokens written from position")):
        with pytest.raises(EngineError, match=said):
            engine.import_state(WHOLE, "handed", dataclasses.replace(state, **wrong))
    assert engine.tokens_read(WHOLE, "handed") == len(prompt)
    after_it = [engine.run(WHOLE, job, tokens=[first.tokens[0]], draft=3) for job in ("handed", "never handed")]
    assert len(after_it[1].drafts) == 3 and (after_it[0].tokens, after_it[0].drafts, after_it[0].sure) == (after_it[1].tokens, after_it[1].drafts, after_it[1].sure)
    engine.import_state(WHOLE, "handed", state)  # ... and one that is taken does let them go, as it always did
    assert engine.run(WHOLE, "handed", tokens=[first.tokens[0]], draft=3).drafts == ()


def test_a_job_the_layer_did_not_follow_has_no_drafts_until_it_reads_its_text_again(kept, after, written):  # noqa: F811
    """The layer follows a job through the passes that ask for drafts and bring their tokens. After a pass that did
    not (one that asked for none at all, though it left the job as long as it was; a hidden state without its
    tokens; a token written in a pass jobs share; a job brought from elsewhere), the job is not refused and drafts
    nothing, whatever it is asked, until it reads its text from the first position; a pass that only takes back
    loses nothing, nor do tokens the engine writes alone. A job dropped leaves nothing of its guessing."""
    engine, _ = kept
    engine = engine()
    front, scoring = parts()
    for ref in (WHOLE, front, scoring):
        engine.load(ref)
    prompt = its_tokens(18, 4)
    out = engine.run(WHOLE, "j", tokens=prompt, last=3, draft=2)  # (its last two positions may be taken back)
    assert out.drafted_after is not None
    drafting = engine.job_bytes(WHOLE, "j")
    engine.run(WHOLE, "j", tokens=[9, 8], rewind=2)  # (the same length, other tokens: by how much the job has read, nothing shows)
    assert engine.job_bytes(WHOLE, "j") < drafting, "what the layer remembered of the job is given up"
    again = engine.run(WHOLE, "j", tokens=[7], draft=2)
    assert again.drafts == () and again.sure == () and again.drafted_after is None and len(again.tokens) == 1
    assert engine.run(WHOLE, "j", tokens=[again.tokens[0]], draft=2).drafted_after is None
    from_the_start = engine.run(WHOLE, "j", tokens=prompt, rewind=len(prompt) + 2, last=4, draft=2)
    chosen = from_the_start.tokens[-1]
    held = next((at for at in range(3) if from_the_start.tokens[at] != prompt[at - 3]), 3)  # (how far the prompt's last tokens are the ones chosen before them)
    stands = prompt[:len(prompt) - 3 + held]
    assert (from_the_start.drafts, from_the_start.sure) == after(stands, from_the_start.tokens[held], 2) and from_the_start.drafted_after == len(stands) + 1
    # taken back alone, and read on with drafts: followed
    engine.rewind(WHOLE, "j", 3)
    on = engine.run(WHOLE, "j", tokens=prompt[-3:], draft=2)
    assert on.tokens == (chosen,) and (on.drafts, on.sure) == after(prompt, chosen, 2) and on.drafted_after == len(prompt) + 1
    # tokens written by the engine itself, alone: followed (the last of them is written and not read)
    wrote = list(engine.generate(WHOLE, "j", [chosen], 2))
    other = (wrote[1] + 1) % 150
    out = engine.run(WHOLE, "j", tokens=[other], draft=2)
    text = [*prompt, chosen, wrote[0], other]
    assert out.drafted_after == len(text) + 1 and (out.drafts, out.sure) == after(text, out.tokens[0], 2)
    # and sharing its passes: not
    assert list(engine.generate(WHOLE, "j", [out.tokens[0]], 2, shared=True))
    assert engine.run(WHOLE, "j", tokens=[5], draft=2).drafted_after is None
    # a token written in a pass jobs share: the job taken back within its last pass and written on, as long as it was
    engine.run(WHOLE, "j", tokens=prompt, rewind=engine.tokens_read(WHOLE, "j"), last=3, draft=2)
    engine.rewind(WHOLE, "j", 2)
    for token in (9, 8):
        assert not isinstance(engine._write_together(WHOLE, {"j": (token, Sampling())})["j"], Exception)
    assert engine.tokens_read(WHOLE, "j") == len(prompt) and engine.run(WHOLE, "j", tokens=[7], draft=2).drafted_after is None
    # a hidden state that came without its tokens: not refused
    hidden = engine.run(front, "cut", tokens=prompt).hidden
    first = engine.run(scoring, "cut", tokens=prompt, hidden=hidden, draft=2)
    assert (first.drafts, first.sure) == after(prompt, chosen, 2) and first.drafted_after == len(prompt) + 1
    token = [first.tokens[0]]
    bare = engine.run(scoring, "cut", hidden=engine.run(front, "cut", tokens=token).hidden, draft=2)
    assert bare.drafted_after is None and bare.drafts == () and len(bare.tokens) == 1
    token = [bare.tokens[0]]
    assert engine.run(scoring, "cut", tokens=token, hidden=engine.run(front, "cut", tokens=token).hidden, draft=2).drafted_after is None
    # a job brought from elsewhere under the name of one the layer followed
    assert engine.run(WHOLE, "k", tokens=prompt, draft=2).drafted_after == len(prompt) + 1
    assert engine.run(WHOLE, "k2", tokens=prompt, draft=1).drafted_after == len(prompt) + 1
    engine.run(WHOLE, "other", tokens=its_tokens(len(prompt), 9))  # (another text as long)
    engine.import_state(WHOLE, "k2", engine.export_state(WHOLE, "other"))
    assert engine.tokens_read(WHOLE, "k2") == len(prompt) and engine.run(WHOLE, "k2", tokens=[4], draft=1).drafted_after is None
    assert engine.job_bytes(WHOLE, "k") > 0
    engine.drop(WHOLE, "k")
    assert engine.job_bytes(WHOLE, "k") == 0


def test_a_job_forked_drafts_as_the_one_it_was_forked_from(kept, after):
    """Forked on the same core, a job is followed by the layer as the one it came from was: it drafts after its next
    pass, whether that reads the token chosen or another, and the job it came from drafts on untouched. Forked as
    the job stood before it read anything (as far back as a model whose layers keep something as it stands only is
    forked), it drafts after the text it then reads. A job the layer did not follow is forked into one it does
    not follow; and each fork's memory is its own."""
    engine, _ = kept
    engine = engine()
    engine.load(WHOLE)
    prompt = its_tokens(18, 4)
    one = engine.run(WHOLE, "k", tokens=prompt, last=4, draft=2)  # (its last three positions may be taken back)
    chosen = one.tokens[-1]
    engine.fork(WHOLE, "k", "same")
    engine.fork(WHOLE, "k", "other")
    engine.fork(WHOLE, "k", "back", upto=0)
    assert all(engine.job_bytes(WHOLE, job) > engine._chunks[WHOLE].jobs[job].nbytes for job in ("same", "other", "back")), "each with what the layer remembers of it"
    for job, read in (("other", [chosen + 1]), ("same", [chosen]), ("back", prompt[3:12]), ("k", [chosen])):
        out = engine.run(WHOLE, job, tokens=read, draft=2)
        text = [*([] if job == "back" else prompt), *read]
        assert out.drafted_after == len(text) + 1 and (out.drafts, out.sure) == after(text, out.tokens[0], 2), job
    again = engine.run(WHOLE, "same", tokens=[9], draft=3)
    assert (again.drafts, again.sure) == after([*prompt, chosen, 9], again.tokens[0], 3)
    on = engine.run(WHOLE, "k", tokens=[11], draft=3)  # (what its forks read since is none of its)
    assert (on.drafts, on.sure) == after([*prompt, chosen, 11], on.tokens[0], 3)
    engine.run(WHOLE, "plain", tokens=prompt)
    engine.fork(WHOLE, "plain", "of plain")
    assert engine.run(WHOLE, "of plain", tokens=[5], draft=2).drafted_after is None
    engine.drop(WHOLE, "k")
    last = engine.run(WHOLE, "other", tokens=[12], draft=1)
    assert (last.drafts, last.sure) == after([*prompt, chosen + 1, 12], last.tokens[0], 1), "its fork goes on without it"


def test_the_layer_is_counted_with_the_chunk_that_gives_scores_and_reads_the_models_table(kept, written):  # noqa: F811
    """What loading takes is what was said beforehand, with and without a chunk that reads tokens beside it: the
    layer's own numbers are the scoring chunk's, once, and the token table it reads is the model's, held for that
    chunk too and counted once (so whoever measures finds the table shared and the layer with what gives scores).
    Unloaded, nothing of it stays; and an engine told of no layer counts none and drafts nothing."""
    engine, _ = kept
    with_layer, without = engine(), engine(layer_at=None)
    front, scoring = parts()
    table = ChunkRef(NAME, Part(0, 0, reads_tokens=True, gives_scores=False))
    sizes = {name: (with_layer.bytes_together(refs), without.bytes_together(refs)) for name, refs in
             {"table": [table], "scores": [scoring], "both": [table, scoring], "front": [front], "whole": [WHOLE], "all": [front, scoring, WHOLE]}.items()}
    layer = with_layer._models[(NAME, "", "", "base")].layer
    own = sum(layer.room_for(piece) for piece in GUESSING)
    assert own > 0 and sizes["table"][0] == sizes["table"][1] and sizes["front"][0] == sizes["front"][1]
    assert sizes["scores"][0] == sizes["scores"][1] + own + sizes["table"][1], "the layer's own, and the table it reads"
    assert sizes["both"][0] == sizes["scores"][0] < sizes["table"][0] + sizes["scores"][0], "the table is counted once"
    assert sizes["whole"][0] == sizes["whole"][1] + own == sizes["all"][0]
    assert layer.room_for("table") == 4 * layer.vocab, "of the table it keeps only each token's shift onto its own first grid"
    for engine_, at in ((with_layer, 0), (without, 1)):
        assert engine_.used_bytes() == 0
        assert engine_.load(scoring) == sizes["scores"][at] == engine_.used_bytes()
        assert engine_.load(table) == sizes["both"][at] - sizes["scores"][at] and engine_.used_bytes() == sizes["both"][at]
        assert engine_.load(WHOLE) == sizes["whole"][at] - sizes["both"][at] and engine_.used_bytes() == sizes["whole"][at]
        engine_.unload(scoring)
        assert engine_.used_bytes() == sizes["whole"][at], "the whole model's chunk still holds all of it, the layer too"
        engine_.unload(WHOLE)
        assert engine_.used_bytes() == sizes["table"][at]
        engine_.unload(table)
        assert engine_.used_bytes() == 0
        seen = []
        assert engine_.load(WHOLE, progress=lambda held, of: seen.append((held, of))) == sizes["whole"][at]
        assert seen[-1] == (sizes["whole"][at],) * 2 and [held for held, _ in seen] == sorted(held for held, _ in seen)
    assert without.guessing_bytes(WHOLE) == (0, 0) and not without.guesses_itself(WHOLE)
    with pytest.raises(EngineError, match="asked for drafts of a chunk with no layer for guessing"):
        without.run(WHOLE, "j", tokens=[1, 2], draft=1)
    # what the layer remembers of a job, said beforehand: so much a position, and so much besides at most
    a_position, besides = with_layer.guessing_bytes(WHOLE)
    assert a_position > 0 and besides > 0
    prompt = its_tokens(30, 5)
    out = with_layer.run(WHOLE, "j", tokens=prompt, draft=3)
    with_layer.run(WHOLE, "j", tokens=[out.tokens[0], *out.drafts], last=4, draft=3)
    spent = with_layer.job_bytes(WHOLE, "j") - with_layer._chunks[WHOLE].jobs["j"].nbytes  # (over what the model's own layers remember of the job)
    assert 0 < spent <= a_position * ROOM + besides
    # a core that times itself on the first whole model it holds gives the layer the threads it settles on, as the model
    timed = engine(core=Processor((1, 1), most=2, laid=None))
    timed.load(WHOLE)
    settled = timed._models[(NAME, "", "", "base")]
    assert timed._core.timed is not None and timed._core.threads != (1, 1)
    assert all((int(opened.model.threads_one), int(opened.model.threads)) == tuple(timed._core.threads) for opened in (settled.whole, settled.layer))
    layer_job = with_layer._chunks[WHOLE].drafting["j"].job
    assert layer_job.nbytes - sum(numbers.nbytes for numbers in layer_job._back) - (layer_job.filling.nbytes if layer_job.filling is not None else 0) <= a_position * ROOM


def test_a_file_that_is_not_the_models_layer_is_said_and_the_model_is_served_without_drafts(kept, written):  # noqa: F811
    """A file beside the model that says nothing of what enters it, or cannot be read, never keeps the model from
    being served: it is said once, in words, and the model writes as it does without. A layer written for other
    numbers than the model's file holds is not used, where what the file holds is known when it is opened; found
    out with a chunk already drafting by it, it is said and the chunk goes on (its guesses hold less often, and
    nothing it writes differs)."""
    engine, path = kept
    trunk, _, arrays, _ = written
    beside = guessing_beside(path)
    prompt = its_tokens(12, 6)
    for spoiled, said in (({key: value for key, value in arrays.items() if key != "enter.kind"}, "does not say what enters it"),
                          ({**arrays, "enter.kind": np.array([7])}, "is not used"), (None, "is not used")):
        if spoiled is None:
            beside.write_bytes(b"not a file of arrays")
        else:
            np.savez(beside, **spoiled)
        one = engine()
        with pytest.warns(UserWarning, match=said):
            one.load(WHOLE)
        assert not one.guesses_itself(WHOLE) and one.guessing_bytes(WHOLE) == (0, 0) and len(one.run(WHOLE, "j", tokens=prompt).tokens) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # (said once: the model is open)
            assert one.bytes_together([WHOLE]) == one.used_bytes()
    np.savez(beside, **{**arrays, "of": np.frombuffer(b"0123456789abcdef", dtype=np.uint8)})
    known = engine()
    with pytest.warns(UserWarning, match="written for other numbers than model.npz holds \\(0123456789abcdef, not [0-9a-f]{16}\\): it is not used$"):
        known.numerics(WHOLE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        known.load(WHOLE)
        known.numerics(WHOLE)
    assert not known.guesses_itself(WHOLE) and known.bytes_together([WHOLE]) == known.used_bytes()
    later = engine()
    later.load(WHOLE)
    assert later.guesses_itself(WHOLE)
    with pytest.warns(UserWarning, match="it is not used; the chunk loaded with it goes on drafting by it"):
        later.numerics(WHOLE)
    assert later.guesses_itself(WHOLE) and later.run(WHOLE, "j", tokens=prompt, draft=1).drafted_after == len(prompt) + 1
    assert later.used_bytes() == later.bytes_together([WHOLE])
    with pytest.warns(UserWarning, match="it is not used$"):
        later.unload(WHOLE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        later.load(WHOLE)
    assert not later.guesses_itself(WHOLE) and later.used_bytes() == later.bytes_together([WHOLE]), "unloaded, it is not held again"

    class Saying(Processor):
        """A core whose models say what the numbers they compute hold (as one that keeps a model laid out in a file of its own does)."""

        def __init__(self, says):
            super().__init__((1, 1), laid=None)
            self.says = says

        def open(self, arrays, beside=None, mapped_from=None):
            model = super().open(arrays, beside=beside, mapped_from=mapped_from)
            model.holds = self.says
            return model

    told = engine(core=Saying("fedcba9876543210"))
    with pytest.warns(UserWarning, match="\\(0123456789abcdef, not fedcba9876543210\\): it is not used$"):
        told.load(WHOLE)  # (known as the model is opened: nothing is read through for it)
    assert not told.guesses_itself(WHOLE)
    same = engine(core=Saying("0123456789abcdef"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same.load(WHOLE)
    assert same.guesses_itself(WHOLE)
    np.savez(beside, **arrays)
    right = engine()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        right.numerics(WHOLE)
        right.load(WHOLE)
        right.numerics(WHOLE)
    assert right.guesses_itself(WHOLE)


def test_a_layer_reads_its_models_table_where_the_model_holds_it(lib, written, tmp_path):  # noqa: F811
    """Opened beside its model, the layer keeps nothing of the token table or of the weights the scores are taken
    against: it points at the model's, which holds them for it, and reads and guesses the same numbers as one
    opened with tables of its own. It is refused where the model does not hold them, and nothing of a piece that
    could not be held stays; a model's numbers without what enters a layer are no layer."""
    trunk, reference, arrays, _ = written
    np.savez(tmp_path / "model.npz", **trunk)
    np.savez(tmp_path / "layer.npz", **arrays)
    core = Processor((1, 1), laid=None)
    numbers, own = np.load(tmp_path / "model.npz"), np.load(tmp_path / "layer.npz")
    model = core.open(numbers, beside=tmp_path / "model.npz")
    its, apart = core.guessing(own, model, numbers, beside=tmp_path / "layer.npz"), opened(lib, trunk, arrays)
    with pytest.raises(ValueError, match="does not hold its token table"):
        its.hold("table")
    assert "table" not in its.kept
    model.hold("table")
    with pytest.raises(ValueError, match="does not hold what its scores are taken against"):
        its.hold("scores")
    assert "scores" not in its.kept
    model.hold("scores")
    sizes = {piece: its.room_for(piece) for piece in GUESSING}
    for piece in GUESSING:
        its.hold(piece)
    assert all(its.held(piece) == sizes[piece] for piece in GUESSING) and all(sizes[piece] == apart.held(piece) for piece in (0, "entering"))
    # ... of the table each token's shift onto its own first grid, of the scores each one's shift and the mixing of its own streams: not the weights
    assert sizes["table"] == 4 * its.vocab and all(apart.held(piece) - sizes[piece] >= its.vocab * its.width for piece in ("table", "scores"))
    text = its_tokens(40, 3)
    before = np.concatenate([np.zeros((1, its.stream_width), dtype=np.int32), left_by(reference, text)[:-1]])
    mine, theirs = its.job(ROOM, reads_tokens=False), apart.job(ROOM, reads_tokens=False)
    one = its.part(mine, hidden=its.enter(text, before), wanted=5, scores=True, left=True)
    two = apart.part(theirs, hidden=apart.enter(text, before), wanted=5, scores=True, left=True)
    assert one[0] == two[0] and np.array_equal(one[1], two[1]) and np.array_equal(one[2], two[2])
    on = its.part(mine, hidden=its.enter([one[0][-1]], one[2][-1], own=True), wanted=1, scores=True, left=True)
    theirs_on = apart.part(theirs, hidden=apart.enter([two[0][-1]], two[2][-1], own=True), wanted=1, scores=True, left=True)
    assert on[0] == theirs_on[0] and np.array_equal(on[1], theirs_on[1]) and np.array_equal(on[2], theirs_on[2])
    with pytest.raises(ValueError, match="does not say what enters it"):
        core.guessing(numbers, model, numbers)
    from fjotur.engines.whole.forward import Mapped

    with pytest.raises(ValueError, match="mapped from a file laid out for this core"):
        core.guessing(own, Mapped.__new__(Mapped), numbers)
    # a model whose record takes a product another way than the layer's would: its weights are not read as they lie
    for name, said in (("run", "its record says run"), ("from_", "its record says from"), ("width", "of a model")):
        was = getattr(model.model, name)
        setattr(model.model, name, was + 8)
        with pytest.raises(ValueError, match=said):
            core.guessing(own, model, numbers)
        setattr(model.model, name, was)
    core.guessing(own, model, numbers)
    for piece in reversed(GUESSING):
        its.let_go(piece)
    numbers.close()
    own.close()
    core.close()


class Untimed(Costs):
    """Passes and guesses that cost what they are taken to cost before any was timed, whatever they took here: so
    that how many guesses are asked and read goes by how they held alone."""

    def __init__(self):
        super().__init__()
        self.seen = []  # what the engine said the layer took: with how many guesses, how long

    def took(self, positions, seconds):
        pass

    def knows_one(self):
        return True

    def drafted(self, guesses, seconds):
        self.seen.append((guesses, seconds))


class TimedForOne(Costs):
    """Costs that know when a pass of one position was timed, as any do, and take every pass and guess to cost
    what it is taken to cost before any was timed."""

    ones = 0  # passes of one position timed

    def took(self, positions, seconds):
        self.ones += positions == 1
        super().took(positions, seconds)

    def against_one(self, positions):
        return 1.0 + self.UNKNOWN * (positions - 1)

    def a_draft(self):
        return self.UNKNOWN


def untimed(engine):
    engine._pass_costs[WHOLE] = Untimed()
    return engine


def told(monkeypatch, whole, wrong=lambda at: False):
    """Has every layer's guesses be the tokens of ``whole`` (a prompt and what the model writes after it, a token at
    a time) that follow the text they are guessed after, but those at the places ``wrong`` says, which are others:
    a layer that is often right, as one trained with its model is and one of numbers by chance is not. The layer
    itself reads on as it does (its own guesses are made, and what gives them back is its own). Gives the list
    that every answer of guesses is added to: after how long a text, and how many."""
    its_own_guesses, asked = drafts.Drafting.drafts, []

    def drafted(self, most, sure_above=0):
        tokens, sure = its_own_guesses(self, most, sure_above)
        if not tokens:
            return tokens, sure
        at = self.drafted_after
        tokens = [(token + 1) % 150 if wrong(place) else token for place, token in enumerate(whole[at:at + len(tokens)], at)]
        asked.append((at, len(tokens)))
        return tokens, sure[:len(tokens)]

    monkeypatch.setattr(drafts.Drafting, "drafts", drafted)
    return asked


@pytest.mark.parametrize("sampling", [Sampling(), Sampling(temperature=0.8, seed=5)], ids=["the best", "drawn"])
def test_writing_alone_the_engine_reads_its_layers_guesses_and_writes_what_a_token_at_a_time_writes(kept, monkeypatch, sampling):
    """``generate`` on a chunk with the layer, nothing looked up in the text: every pass asks the layer for guesses
    and the next reads them. With a layer that is mostly right, guesses hold and are written without a pass of
    their own, a guess that did not hold costs nothing of what is written, and the pass after it guesses again;
    with the layer as it is (numbers by chance, right of nothing), the same text, a pass a token, and it is soon
    asked for nothing more. Without the layer's file, nothing is guessed."""
    engine, numbers = kept
    one = untimed(engine())
    one.load(WHOLE)
    prompt = its_tokens(18, 4)
    truth = its_own(one, prompt, 30, sampling)
    assert list(one.generate(WHOLE, "as it is", prompt, 30, sampling)) == truth
    assert one.guessed["tokens"] == 29 and one.guessed["of_the_layer_held"] == 0 < one.guessed["of_the_layer"] < 12, "tried, and given up"
    assert one.guessed["passes"] == 29 and one._layer_held[WHOLE][0] < 0.5, "and the next text of the model is told how they held"
    with monkeypatch.context() as patched:
        asked = told(patched, [*prompt, *truth], wrong=lambda at: at % 7 == 3)
        two = untimed(engine())
        two.load(WHOLE)
        assert list(two.generate(WHOLE, "g", prompt, 30, sampling)) == truth
    guessed = two.guessed
    assert guessed["tokens"] == 29 and guessed["guessed"] == guessed["of_the_layer"] and guessed["held"] == guessed["of_the_layer_held"]
    assert 10 <= guessed["held"] < guessed["guessed"], "most hold, and those at the places told wrong do not"
    assert guessed["passes"] == 29 - guessed["held"] < 20, "a guess that held is a token written without a pass of its own"
    assert len(asked) >= guessed["passes"] - 2, "a pass whose guesses did not all hold is asked for guesses as any other"
    assert [at for at, _ in asked] == sorted({at for at, _ in asked}) and asked[0][0] == len(prompt) + 1, "each after the text as it then stood"
    assert two.tokens_read(WHOLE, "g") == len(prompt) + 29, "the token written last is not read; nothing guessed is left read"
    assert two._layer_held[WHOLE][0] > 0.5
    seen = two._pass_costs[WHOLE].seen
    assert len(seen) == guessed["passes"] and [many for many, _ in seen if many] == [many for _, many in asked[1:]], "what the layer took with each pass is said, with how many it gave"
    assert all(0 < took < 5 for _, took in seen)
    bare = engine(layer_at=None)
    bare.load(WHOLE)
    assert list(bare.generate(WHOLE, "g", prompt, 30, sampling)) == truth and bare.guessed == {}
    looked_up = engine(layer_at=None, guesses=FromTheText())  # (and what is looked up in the text is read as ever)
    looked_up.load(WHOLE)
    assert list(looked_up.generate(WHOLE, "g", prompt, 30, sampling)) == truth and looked_up.guessed["of_the_layer"] == 0


def test_a_layer_whose_guesses_missed_for_a_stretch_is_tried_again_and_read_again_once_they_hold(kept, monkeypatch):
    """A stretch of the text the layer guesses wrong, and after it one it guesses right: asked for nothing more
    after a few misses, it is asked for one guess every so many passes all the same, and once one of those holds
    its guesses are read with every pass again. What is written is what a token at a time writes."""
    engine, _ = kept
    plain = untimed(engine())
    plain.load(WHOLE)
    prompt = its_tokens(18, 4)
    truth = its_own(plain, prompt, 44, Sampling())
    stretch = range(len(prompt) + 2, len(prompt) + 16)
    asked = told(monkeypatch, [*prompt, *truth], wrong=lambda at: at in stretch)
    one = untimed(engine())
    one.load(WHOLE)
    assert list(one.generate(WHOLE, "g", prompt, 44, Sampling())) == truth
    within = [at for at, _ in asked if at in stretch]
    after_it = [at for at, _ in asked if at > stretch[-1]]
    # In the stretch: asked until three had missed, then once after FromItsLayer.SOON passes; not with every pass.
    assert 3 <= len(within) <= 6, within
    # After it the first guess tried holds, and from then on every pass is asked and its guess read: about a token
    # in two is written without a pass of its own.
    assert len(after_it) >= 8 and one.guessed["of_the_layer_held"] >= 8, (after_it, one.guessed)
    assert one.guessed["passes"] == 43 - one.guessed["held"] <= 35
    assert one.tokens_read(WHOLE, "g") == len(prompt) + 43


def test_writing_ends_at_a_token_that_stops_it_and_the_job_is_followed_on(kept, after, monkeypatch):
    """A guess that is a token to stop at is not read, nor any after it: the writing ends with that token as the
    model's own choice, unread, and the job stands where a token at a time leaves it. Read on, by ``run`` or
    written on by ``generate``, it drafts as a job followed all along. A caller that stops listening in the middle
    of what a pass wrote leaves the job at the token it was given last, and the layer with it."""
    engine, _ = kept
    engine = untimed(engine())
    engine.load(WHOLE)
    prompt = its_tokens(18, 4)
    truth = its_own(engine, prompt, 30)
    ends = next(at for at in range(8, 30) if truth[at] not in truth[:at])  # (the first place the token stands)
    with monkeypatch.context() as patched:
        asked = told(patched, [*prompt, *truth])
        assert list(engine.generate(WHOLE, "g", prompt, 30, stop={truth[ends]})) == truth[:ends + 1]
        assert engine.guessed["held"] == engine.guessed["guessed"] > 4, "every guess read held: the token to stop at was not one of them"
        assert engine.tokens_read(WHOLE, "g") == len(prompt) + ends
        assert asked
        # listening to less than a pass wrote
        writing = engine.generate(WHOLE, "left", prompt, 30)
        heard = [next(writing) for _ in range(2)]
        assert engine._ahead[(WHOLE, "left")] == 2, "the pass that wrote the second has read two guesses past it"
        writing.close()
        assert heard == truth[:2] and engine.tokens_read(WHOLE, "left") == len(prompt) + 1
    on = engine.run(WHOLE, "g", tokens=[truth[ends]], draft=2)
    text = [*prompt, *truth[:ends + 1]]
    assert on.tokens == (truth[ends + 1],) and on.drafted_after == len(text) + 1 and (on.drafts, on.sure) == after(text, on.tokens[0], 2)
    left = engine.run(WHOLE, "left", tokens=[heard[-1]], draft=2)
    text = [*prompt, *heard]
    assert left.tokens == (truth[len(heard)],) and left.drafted_after == len(text) + 1 and (left.drafts, left.sure) == after(text, left.tokens[0], 2)
    with monkeypatch.context() as patched:
        told(patched, [*prompt, *truth])
        before = dict(engine.guessed)
        assert list(engine.generate(WHOLE, "g", [truth[ends + 1]], 6)) == truth[ends + 2:ends + 8]
        assert engine.guessed["passes"] - before["passes"] <= 3 and engine.guessed["held"] - before["held"] >= 3, "the pass that read the new token drafted for the next"


def test_a_job_forked_or_read_without_the_layer_is_written_on_as_it_stands(kept, monkeypatch):
    """A job forked from one the layer followed is written on with the layer's guesses from its first pass; one the
    layer did not follow is written on a pass a token, asked and given nothing. Guesses looked up in the text and
    the layer's are both there for a pass to read, and what is written is the same."""
    engine, _ = kept
    one = untimed(engine())
    one.load(WHOLE)
    prompt = its_tokens(18, 4)
    truth = its_own(one, prompt, 30)
    with monkeypatch.context() as patched:
        asked = told(patched, [*prompt, *truth])
        assert list(one.generate(WHOLE, "a", prompt, 9)) == truth[:9]
        one.fork(WHOLE, "a", "b")
        before = dict(one.guessed)
        assert list(one.generate(WHOLE, "b", [truth[8]], 8)) == truth[9:17]
        held = one.guessed["of_the_layer_held"] - before["of_the_layer_held"]
        assert held >= 4 and one.guessed["passes"] - before["passes"] == 7 - held and (len(prompt) + 10, 2) in asked, "the pass that read its first token drafted"
        one.run(WHOLE, "plain", tokens=prompt[:10])
        before = dict(one.guessed)
        assert list(one.generate(WHOLE, "plain", prompt[10:], 9)) == truth[:9]
        assert one.guessed["passes"] - before["passes"] == 8 and one.guessed["guessed"] == before["guessed"], "not followed: nothing to read"
        both = untimed(engine(guesses=FromTheText()))
        both.load(WHOLE)
        again = [*prompt, *truth[:6], *prompt]  # (a text that repeats itself: something to look up)
        its = its_own(both, again, 16)
        told(patched, [*again, *its], wrong=lambda at: at % 5 == 0)
        assert list(both.generate(WHOLE, "g", again, 16)) == its
        assert 0 < both.guessed["of_the_layer_held"] <= both.guessed["held"] and both.guessed["passes"] < 15
        assert 0 < both.guessed["of_the_layer"] < both.guessed["guessed"], "passes read the one's guesses, and passes the other's"


def test_no_more_guesses_are_asked_of_the_layer_than_the_next_pass_may_read(kept, monkeypatch):
    """On a core that gives back two positions of a pass, a pass reads two guesses at most, and the layer is asked
    for two, however they have held; and for no more than are left to write after the pass's own token and the
    next pass's."""
    engine, _ = kept
    engine = untimed(engine())
    engine.load(WHOLE)
    engine._layer_held[WHOLE] = [0.95] * 16  # (they have been holding: as many as may be read are worth asking)
    prompt = its_tokens(18, 4)
    truth = its_own(engine, prompt, 30)
    asked = told(monkeypatch, [*prompt, *truth])
    assert list(engine.generate(WHOLE, "far", prompt, 6)) == truth[:6]
    assert [many for _, many in asked] == [4] and engine.guessed["passes"] == 1, "four after the prompt's token and the next: all held, and none is asked where nothing is left to write"
    engine._chunks[WHOLE].source.whole.gives_back = 2
    del asked[:]
    before = engine.guessed["passes"]
    assert list(engine.generate(WHOLE, "near", prompt, 12)) == truth[:12]
    assert [many for _, many in asked] == [2, 2, 2, 1] and engine.guessed["passes"] - before == 4, "three tokens a pass, and the last two in one"


def test_the_first_pass_of_one_position_is_timed_before_any_guess_is_read(kept, monkeypatch):
    """Where nothing has been timed yet, the first pass after the prompt's reads no guess, though it has some: what
    a longer pass and a guess cost is held against a pass of one position, and a layer whose guesses are always
    there would leave none to be timed. After it, guesses are read."""
    engine, _ = kept
    engine = engine()
    engine.load(WHOLE)
    engine._pass_costs[WHOLE] = TimedForOne()
    prompt = its_tokens(18, 4)
    truth = its_own(engine, prompt, 8)
    asked = told(monkeypatch, [*prompt, *truth])
    assert list(engine.generate(WHOLE, "first", prompt, 3)) == truth[:3]
    assert asked == [(len(prompt) + 1, 1)], "the prompt's pass was asked for the one guess the next could read"
    assert engine.guessed["passes"] == 2 and engine.guessed["guessed"] == 0, "and it was not read: a pass of one position, timed"
    assert engine._pass_costs[WHOLE].knows_one()
    assert list(engine.generate(WHOLE, "next", prompt, 3)) == truth[:3]
    assert engine.guessed["passes"] == 3 and engine.guessed["guessed"] == engine.guessed["of_the_layer_held"] == 1, "now it is"
    # and again after so many passes with guesses: a pass of one position, though guesses are there
    engine._layer_held[WHOLE][:] = [0.95] * 16
    costs = engine._pass_costs[WHOLE]
    before = costs.ones
    assert list(engine.generate(WHOLE, "long", prompt, 8)) == truth
    assert costs.ones == before, "(none in a text this short: every pass read guesses)"
    costs._since_one = Costs.AGAIN
    held = engine.guessed["held"]
    assert list(engine.generate(WHOLE, "again", prompt, 8)) == truth
    assert costs.ones == before + 1 and costs.knows_one() and engine.guessed["held"] > held


@pytest.mark.parametrize("drawn", [Sampling(), Sampling(temperature=0.8, seed=11)], ids=["the best", "drawn"])
@pytest.mark.parametrize("right", [True, False], ids=["a guesser that agrees", "a guesser that never does"])
def test_a_batch_job_is_written_the_same_with_a_guesser_beside_its_model_as_without(kept, right, drawn):
    """The queue's own guessing for a batch job (a guesser beside the main model on its device proposes, the main
    line checks in a pass), drawn by the best token or by a temperature and a seed: what it writes is what the main
    line writes by itself, a token a pass, whether the guesses hold or none do. What is written goes by the main
    model's own scores and the seed; the guesser only proposes. Here it proposes the model's own best tokens after
    the prompt, or always another."""
    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.contract import Output, Slot
    from fjotur.dispatch import GuessCosts, GuessForBatch, HelpTheWaiting
    from fjotur.jobs import JobQueue

    engine, _ = kept
    prompt = its_tokens(18, 4)
    alone = engine(layer_at=None)
    alone.load(WHOLE)
    truth = its_own(alone, prompt, 24, drawn)
    best = [*prompt, *its_own(alone, prompt, 30)]  # what the model writes taking its best token: what a good guesser offers

    class Guesser(FakeEngine):
        def run(self, ref, job, **kw):
            out = super().run(ref, job, **kw)
            at = len(self.history[(ref, job)])
            token = best[at] if at < len(best) else 0
            return Output(tokens=(token if right else (token + 1) % 150,), read=out.read)

    guess = ChunkRef("small")
    one, passes = engine(layer_at=None), []
    run = one.run
    one.run = lambda ref, job, **kw: (passes.append(job), run(ref, job, **kw))[1]
    main, guesser = DeviceAgent("main", one, 10**10), DeviceAgent("g", Guesser(), 10**10)
    main.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    guesser.assign([Slot("0", 1, None, frozenset({guess}))])
    pays = GuessCosts(write_ms=40.0, pass_ms={2: 50.0}, guess_ms=6.0, accept=0.7)
    queue = JobQueue(GuessForBatch(HelpTheWaiting(), pays), [(main, WHOLE)], 1, guesser=(guesser, guess))
    assert [token for token, _ in queue.submit("plain", prompt, 24, drawn)] == truth
    assert [token for token, _ in queue.submit("batch", prompt, 24, drawn, kind="batch")] == truth
    assert passes.count("batch") > 0 and not queue.cleanup_errors
    if right and drawn.temperature == 0:  # its guesses hold: more tokens written than passes of the main model
        assert passes.count("batch") < 24
