"""The layer a model carries for guessing at tokens to come, on the processor's core: what enters it, the layer as a
model of one layer, and a job's guesses kept in step with the model's text (``fjotur.engines.whole.drafts``), each
set against the reference (``reference/guessing_layer_spec.py``), number for number."""

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "reference"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import guessing_layer_spec  # noqa: E402
import integer_model  # noqa: E402
import integer_spec  # noqa: E402
from fjotur.engines.whole import chance, drafts  # noqa: E402
from fjotur.engines.whole import forward as core  # noqa: E402
from test_guessing_layer import in_whole_numbers, with_a_guessing_layer  # noqa: E402
from test_integer_forward import its_tokens  # noqa: E402


@pytest.fixture(scope="module")
def lib():
    return core.build()


@pytest.fixture(scope="module", params=[16, 32])
def written(request, tmp_path_factory):
    """The small model in whole numbers and its guessing layer written for it, the weights as they come and (a run
    of 32 columns, from a file that keeps them so) in runs of small whole numbers: the model's arrays, its
    reference, the layer's arrays, and the layer's reference."""
    import gguf
    from gguf_files import a_gguf_of_several_streams

    directory, said = with_a_guessing_layer(tmp_path_factory.mktemp("weights"))
    source = integer_model.Files(directory)
    if request.param == 32:
        source = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(directory, directory / "model.gguf")), said)
    with torch.no_grad():
        trunk, reference, _, arrays = in_whole_numbers(source, run=request.param, every=2 if request.param == 16 else 3)
        return trunk, reference, arrays, guessing_layer_spec.Whole(arrays, trunk)


def opened(lib, trunk, arrays, **more):
    """The layer on the processor's core: its own numbers, with the model's tables beside them."""
    return core.Whole({**arrays, **{key: trunk[key] for key in trunk if key.startswith(("embed.", "head."))}}, lib, 1, **more)


def left_by(reference, tokens):
    """The streams a whole-number model leaves at each position of a text (after its last layer), a row a position."""
    with torch.no_grad():
        return guessing_layer_spec.the_models_streams(reference, [*tokens, tokens[-1]])[1:].numpy().astype(np.int32)


def test_what_enters_the_layer_on_the_core_is_the_references(lib, written):
    """A token's row and the streams before it, brought to length one and summed, are the reference's numbers: read
    as the model's streams and as the layer's own (another number under the root), with nothing before the first
    position, for streams and tokens at the limits of what can come, and where a row or a sum is cut off at the
    stream's limit. The piece is one more a core holds and
    lets go, its size said beforehand; a model has none, and neither is asked for what enters."""
    trunk, reference, arrays, whole = written
    its = opened(lib, trunk, arrays)
    assert its.layers == 1 and its.enters is not None and "entering" in its.kept
    text = its_tokens(48, 4)
    with torch.no_grad():
        streams = guessing_layer_spec.the_models_streams(reference, text)
        for own in (False, True):
            assert np.array_equal(its.enter(text, streams.numpy(), own=own), whole.entering(text, streams, own=own).numpy()), own
        # values no text brings: streams at their limit either way, all alike, nearly nothing; the first and the last token
        made = torch.Generator().manual_seed(5)
        limit = integer_spec.STREAM
        odd = torch.stack([torch.full((256,), limit), torch.full((256,), -limit), torch.randint(-limit, limit + 1, (256,), generator=made),
                           torch.randint(-3, 4, (256,), generator=made), torch.zeros(256, dtype=torch.int64), torch.randint(-limit, limit + 1, (256,), generator=made) >> 9])
        tokens = [0, int(trunk["embed.f"].shape[0]) - 1, 5, 6, 7, 8]
        for own in (False, True):
            assert np.array_equal(its.enter(tokens, odd.numpy(), own=own), whole.entering(tokens, odd, own=own).numpy()), own
        assert not np.array_equal(its.enter(tokens[3:5], odd[3:5].numpy(), own=True), its.enter(tokens[3:5], odd[3:5].numpy()))  # (small streams: what stands under the root tells)
        # ... and where a token's row, taken onto the streams' grid, passes the stream's limit, and where what enters does: each cut off there
        said = bytes(arrays["of"]).decode()
        coarse = {**trunk, "embed.f": trunk["embed.f"] - 12}
        large = {**arrays, "enter.token.f": arrays["enter.token.f"] - 9}
        for layers, models, what in ((arrays, coarse, "a token's row"), (large, trunk, "what enters")):
            theirs, mine = guessing_layer_spec.Whole(layers, models, said), opened(lib, models, layers)
            want = theirs.entering(text, streams).numpy()
            assert np.array_equal(mine.enter(text, streams.numpy()), want), what
            if what == "what enters":
                assert int((np.abs(want) == limit).sum()) > 20
            else:
                assert int((theirs.ref.rows(torch.as_tensor(text), int(arrays["enter.in.f"][0])).abs() == limit).sum()) > 20
    with pytest.raises(ValueError, match="not a token, or a stream past its limit"):
        its.enter([5], np.full((1, 256), limit + 1))
    with pytest.raises(ValueError, match="not a token, or a stream past its limit"):
        its.enter([int(trunk["embed.f"].shape[0])], np.zeros((1, 256)))
    said = its.room_for("entering")
    assert 0 < its.held("entering") <= said + 64
    its.let_go("entering")
    assert its.entering is None and "entering" not in its.kept
    with pytest.raises(ValueError, match="nothing enters this as a layer for guessing"):
        its.enter([5], np.zeros((1, 256)))
    its.hold("entering")
    assert np.array_equal(its.enter(text[:3], streams[:3].numpy()), whole.entering(text[:3], streams[:3]).numpy())
    model = core.Whole(trunk, lib, 1)
    assert model.enters is None and "entering" not in model.kept
    with pytest.raises(ValueError, match="nothing enters a model as a layer for guessing"):
        model.hold("entering")
    with pytest.raises(ValueError, match="nothing enters this as a layer for guessing"):
        model.enter([5], np.zeros((1, 256)))


def test_a_pass_that_ends_the_model_leaves_its_streams_beside_the_scores(lib, written):
    """The model's pass gives the streams its last layer left beside its scores, where asked: the reference's, and
    what the same pass gives of tokens and scores without them. A pass several jobs share gives each job's. A part
    that does not end the model gives its streams alone, and is not asked for both."""
    trunk, reference, _, _ = written
    model = core.Whole(trunk, lib, 1)
    text = its_tokens(30, 7)
    plain, with_them = model.job(64), model.job(64)
    chosen, rows = model.part(plain, tokens=text, wanted=4, scores=True)
    its_chosen, its_rows, left = model.part(with_them, tokens=text, wanted=4, scores=True, left=True)
    assert its_chosen == chosen and np.array_equal(its_rows, rows) and np.array_equal(left, left_by(reference, text))
    only, after = model.part(with_them, tokens=[9], left=True)
    assert only == model.part(plain, tokens=[9]) and np.array_equal(after, left_by(reference, [*text, 9])[-1:])
    others = [its_tokens(12, 8), its_tokens(17, 9)]
    jobs = [model.job(64) for _ in others]
    for job, other in zip(jobs, others):
        model.part(job, tokens=other[:-1])
    alone = [model.job(64) for _ in others]
    wanted = [model.part(job, tokens=other, left=True) for job, other in zip(alone, others)]
    chosen, left = model.together(jobs, [other[-1] for other in others], left=True)
    assert chosen == [one[0][0] for one in wanted] and all(np.array_equal(left[at], one[1][-1]) for at, one in enumerate(wanted))
    front = model.job(64, 0, 1, gives_scores=False)
    with pytest.raises(ValueError, match="the stream is given beside the scores where the part ends the model"):
        model.part(front, tokens=text, left=True)


def a_job_alike(mine, theirs):
    """What two jobs of the layer remember of the positions read is the same numbers: keys and values, and where
    positions are chosen the groups' keys and the sum the group not yet whole has come to."""
    assert mine.read == theirs.read
    assert all(np.array_equal(a, b) for a, b in zip(mine.layer(0), theirs.layer(0), strict=True))


def test_the_layer_as_a_model_of_one_layer_reads_and_guesses_as_the_reference(lib, written):
    """Handed what enters it, the layer's pass leaves the reference's streams and gives its scores, past where every
    position looks at all before it too; and guesses further on, each read as a position like any other by the
    layer's own streams, are the reference's guesses: their tokens and their scores. A job marked before its
    guesses and put back there stands as one that never guessed, and gives its last positions back as before."""
    trunk, reference, arrays, whole = written
    its = opened(lib, trunk, arrays)
    text = its_tokens(48, 4)
    with torch.no_grad():
        streams = guessing_layer_spec.the_models_streams(reference, text)
        read = whole.read(text, streams)
        job = its.job(64, reads_tokens=False)
        best, scores, after = its.part(job, hidden=its.enter(text, streams.numpy()), wanted=len(text), scores=True, left=True, to_take_back=6)
        assert np.array_equal(after, read.after.numpy()) and np.array_equal(scores, whole.scores(read.after).numpy()) and best == scores.argmax(-1).tolist()
        mark = job.marked()
        untouched = its.job(64, reads_tokens=False)
        its.part(untouched, hidden=its.enter(text, streams.numpy()), wanted=0, to_take_back=6)
        a_job_alike(job, untouched)
        # three guesses on after the last position, against the reference's (which guesses after any position: here the last)
        _, _, further = guessing_layer_spec.through(whole, text, streams, deep=3, at=[len(text) - 1], only_at=True)
        token, own = best[-1], after[-1]
        for _, guessed, their_scores in further:
            assert token == int(guessed[0])
            (token,), rows, own = its.part(job, hidden=its.enter([token], own, own=True), wanted=1, scores=True, left=True)
            assert np.array_equal(rows[0], their_scores[0].numpy())
            own = own[0]
        assert job.read == len(text) + 3
        its.part(job, hidden=its.enter([9, 20, 31, 7, 44], after[:5], own=True), wanted=0, to_take_back=5)  # (a pass kept since: what the marked one kept is written over)
        job.back_to(mark)
        a_job_alike(job, untouched)
        for back in (3, 2):  # ... and its last pass's positions are given back as that pass kept them (then that of the three read again)
            job.take_back(back)
            untouched.take_back(back)
            a_job_alike(job, untouched)
            for one in (job, untouched):
                its.part(one, hidden=its.enter(text[-back:], streams[-back:].numpy()), wanted=0, to_take_back=6)
            a_job_alike(job, untouched)
    model = core.Whole(trunk, lib, 1)
    if model.kinds and any(kind == core.by_grids.MATRIX for kind in model.kinds):
        with pytest.raises(ValueError, match="a job of layers that look back is marked"):
            model.job(64).marked()


def test_how_sure_a_guess_is_is_the_best_tokens_share_among_the_best_few():
    """How sure a guess is: the best-scoring token's share of the chance among the ten best, of 2^16, by whole
    numbers; it is what a softmax over those ten scores gives the best, to the table's fineness. One token far
    above the rest is as sure as can be; scores all alike are a tenth sure; and of two that score alike at the top
    neither is more than half."""
    made = np.random.default_rng(3)
    for spread in (0.5, 2.0, 6.0):
        row = np.floor(made.normal(0.0, spread, 5000) * 2**chance.LOGIT).astype(np.int32)
        few = np.sort(row)[-10:].astype(np.float64) / 2.0**chance.LOGIT
        want = float(1.0 / np.exp(few - few.max()).sum())
        assert abs(chance.sure_of(row) / 2.0**chance.SURE - want) < 2.0**-14, spread
        assert chance.sure_of(row, few=1) == 1 << chance.SURE and chance.sure_of(row, few=2) > chance.sure_of(row) > chance.sure_of(row, few=5000) > 0
    alone = np.zeros(300, dtype=np.int32)
    alone[41] = 40 << chance.LOGIT
    assert chance.sure_of(alone) == 1 << chance.SURE and chance.sure_of(np.zeros(300, dtype=np.int32)) == (1 << chance.SURE) // 10
    alone[7] = 40 << chance.LOGIT
    assert chance.sure_of(alone) == 1 << (chance.SURE - 1) and chance.sure_of(np.array([7], dtype=np.int32)) == 1 << chance.SURE
    assert chance.sure_of(np.array([3, 1, 2], dtype=np.int32)) == chance.sure_of(np.array([2, 3, 1], dtype=np.int32)) < 1 << chance.SURE


def fresh(its, reference, text, chosen, room=64):
    """A job's guessing that has read a text in one pass of the model, and the token chosen after it."""
    one = drafts.Drafting(its, room)
    assert one.follow(0, text, left_by(reference, text), len(text), chosen)
    return one


def test_a_jobs_guesses_stand_as_the_models_text_does_whatever_was_guessed_and_taken_back(lib, written):
    """After each pass of the model the layer reads what the pass settled and the token chosen, and guesses on.
    Whatever came before (guesses borne out, some of them, none; the model taken back further; the token read
    next not the one chosen; more of a pass kept than its choices bore out), the job stands, number for number,
    as one that read the text as it now is in one pass, and guesses the same tokens, as sure. The guesses are the
    reference's. Where the model's text is somewhere the layer cannot follow, it says so and guesses nothing,
    until the text is read from its start."""
    trunk, reference, arrays, whole = written
    its = opened(lib, trunk, arrays)
    text = its_tokens(40, 4)

    def same_as_fresh(one, text, chosen, most=3):
        again = fresh(its, reference, text, chosen)
        assert one.text == again.text == len(text) and one.ahead == again.ahead == chosen and one.drafted_after == len(text) + 1
        mine, theirs = one.drafts(most), again.drafts(most)
        assert mine == theirs and len(mine[0]) == most and all(0 < sure <= 1 << chance.SURE for sure in mine[1])
        assert one.drafts(most) == mine, "asked again: the same"
        one.job.back_to(one._mark)
        again.job.back_to(again._mark)
        a_job_alike(one.job, again.job)
        assert one.drafts(most) == mine and one.job.read == len(text) + most  # (the next pass finds it past its guesses, all but the last read)
        return mine[0]

    entered, enter = [], its.enter
    its.enter = lambda tokens, streams, own=False: entered.append((len(tokens), own)) or enter(tokens, streams, own=own)

    def read_since():
        """The positions read since last asked, by the model's streams and by the layer's own."""
        mine = [sum(count for count, own in entered if own == which) for which in (False, True)]
        entered.clear()
        return mine

    one = drafts.Drafting(its, 64)
    assert one.drafted_after is None and one.drafts(3) == ([], [])
    assert one.follow(0, text[:22], left_by(reference, text[:22]), 22, 77)
    guessed = same_as_fresh(one, text[:22], 77)
    with torch.no_grad():  # the reference's guesses after the same text and token: the best-scoring token after each
        gone_on = [*text[:22], 77]
        _, firsts, further = guessing_layer_spec.through(whole, gone_on, guessing_layer_spec.the_models_streams(reference, gone_on), deep=2, at=[22], only_at=True)
        assert guessed == [int(further[0][1][0]), int(further[1][1][0]), int(further[1][2][0].argmax())]
        # ... and how sure of each is by the reference's scores after the position before it
        scored = [(torch.cat(firsts) if isinstance(firsts, (list, tuple)) else firsts)[0], further[0][2][0], further[1][2][0]]
        assert one.drafts(3)[1] == [chance.sure_of(row.numpy()) for row in scored] and len(set(one.drafts(3)[1])) > 1

    def passed(so_far, more, upto, chosen):
        """A pass of the model over ``more`` after the text ``so_far``, of which the first ``upto`` are borne out."""
        return one.follow(len(so_far), more, left_by(reference, [*so_far, *more])[len(so_far):], upto, chosen)

    # the token chosen and the three guesses read by the model: two of the guesses borne out, and another token chosen
    so_far = text[:22]
    read_since()
    assert passed(so_far, [77, *guessed], 3, 55)
    assert read_since() == [3, 0], "the token chosen was read ahead already: the two guesses borne out, by the model's streams this time, and the token chosen after them"
    so_far = [*so_far, 77, *guessed[:2]]
    guessed = same_as_fresh(one, so_far, 55)
    # none borne out (the model chose otherwise after the token it had chosen)
    assert passed(so_far, [55, *guessed], 1, 31)
    so_far = [*so_far, 55]
    guessed = same_as_fresh(one, so_far, 31)
    # all borne out, and the pass's last choice read ahead
    assert passed(so_far, [31, *guessed], 4, 12)
    so_far = [*so_far, 31, *guessed]
    same_as_fresh(one, so_far, 12)
    # the model taken back three of that pass's positions, further than the layer would have it, and reading another way from there
    so_far = so_far[:-3]
    assert passed(so_far, [21, 22], 2, 23)
    so_far = [*so_far, 21, 22]
    same_as_fresh(one, so_far, 23)
    # the token read next is not the one chosen (whoever feeds the model decided otherwise)
    read_since()
    assert passed(so_far, [99], 1, 14)
    assert read_since() == [2, 0], "the position read ahead again, with the token that came, and the one after"
    so_far = [*so_far, 99]
    same_as_fresh(one, so_far, 14)
    read_since()
    assert one.drafts(3) and read_since() == [0, 2], "of three guesses the first two are read, by the layer's own streams"
    # more of a pass kept than the layer was told its choices bore out: the positions between are read from what was kept of that pass
    assert passed(so_far, [14, 60, 61, 62], 2, 70)
    assert one.text == len(so_far) + 2
    so_far = [*so_far, 14, 60, 61, 62]
    assert passed(so_far, [63], 1, 64)
    so_far = [*so_far, 63]
    same_as_fresh(one, so_far, 64)
    # guesses that stop where one is not sure enough; none asked; and no scores wanted of the position ahead
    tokens, sure = one.drafts(3)
    assert one.drafts(3, sure_above=min(sure[:2]) + 1)[0] == tokens[:sure.index(min(sure[:2]))] and one.drafts(3, sure_above=(1 << chance.SURE) + 1) == ([], [])
    assert one.drafts(0) == ([], []) and one.drafts(1) == (tokens[:1], sure[:1]) and one.drafts(1, sure_above=sure[0]) == (tokens[:1], sure[:1])
    assert one.follow(len(so_far), [64], left_by(reference, [*so_far, 64])[-1:], 1, 65, scored=False) and one.drafts(3) == ([], []) and one.drafted_after is None
    so_far = [*so_far, 64]
    assert passed(so_far, [65], 1, 66)
    so_far = [*so_far, 65]
    same_as_fresh(one, so_far, 66)

    # somewhere it cannot follow: the model's text is longer than what it read and what was kept of the last pass
    assert not one.follow(len(so_far) + 5, [1], left_by(reference, [1]), 1, 2) and one.lost and one.drafts(3) == ([], []) and one.drafted_after is None
    assert not one.follow(len(so_far) + 6, [2], left_by(reference, [2]), 1, 3) and one.lost
    assert one.follow(0, text[:9], left_by(reference, text[:9]), 9, 4) and not one.lost
    same_as_fresh(one, text[:9], 4)
    # ... or the model was taken back further than the layer's last pass kept (here it kept one position)
    short = drafts.Drafting(its, 64)
    short.gives_back = 1
    assert short.follow(0, text[:30], left_by(reference, text[:30]), 30, 5) and not short.follow(26, [8], left_by(reference, [*text[:26], 8])[-1:], 1, 9) and short.lost
    # of a long pass only the last positions' streams are kept: the one before the position read ahead is among them
    tight = drafts.Drafting(its, 64)
    tight.kept = 3
    assert tight.follow(0, text[:30], left_by(reference, text[:30]), 30, 5) and tight.follow(30, [8], left_by(reference, [*text[:30], 8])[-1:], 1, 9)
    assert tight.drafts(2) == fresh(its, reference, [*text[:30], 8], 9).drafts(2)
    with pytest.raises(ValueError, match="at least the first is"):
        one.follow(9, [4], left_by(reference, [*text[:9], 4])[-1:], 0, 5)

    # a text as long as there is room for: nothing is read ahead of the model's last position, and nothing guessed
    full = drafts.Drafting(its, 12)
    assert not full.follow(0, text[:12], left_by(reference, text[:12]), 12, 5) and not full.lost and full.text == 12 and full.drafts(3) == ([], [])
    near = drafts.Drafting(its, 12)
    assert near.follow(0, text[:10], left_by(reference, text[:10]), 10, 5) and near.drafts(5)[0] == fresh(its, reference, text[:10], 5).drafts(2)[0]
    assert near.nbytes > near.job.nbytes


def test_a_job_comes_to_stand_as_another_and_what_guessing_takes_of_memory_is_said_beforehand(lib, written):
    """A job made to stand as another remembers the same numbers, and gives its last positions back as that one
    does; jobs of other rooms are not made alike. What a job's guessing takes of memory at most is said from the
    layer alone, so much a position and so much besides: a job that has read a pass longer than it keeps, kept as
    much of it as it ever does, and guessed, takes that."""
    trunk, reference, arrays, _ = written
    its = opened(lib, trunk, arrays)
    text = its_tokens(80, 6)
    streams = left_by(reference, text)
    before = np.concatenate([np.zeros((1, its.stream_width), dtype=np.int32), streams[:-1]])
    one, other, never = its.job(64, reads_tokens=False), its.job(64, reads_tokens=False), its.job(64, reads_tokens=False)
    its.part(one, hidden=its.enter(text[:40], before[:40]), wanted=0, to_take_back=6)
    its.part(other, hidden=its.enter(text[40:57], before[40:57]), wanted=0, to_take_back=9)  # (it stood elsewhere, with more kept)
    for copy, backs in ((other, (4, 2)), (never, (2, 1))):  # (the second as the first left it: its last pass was of two positions)
        copy.stands_as(one)
        a_job_alike(copy, one)
        for back in backs:
            for job in (copy, one):
                job.take_back(back)
                its.part(job, hidden=its.enter(text[40 - back:40], before[40 - back:40]), wanted=0, to_take_back=6)
            a_job_alike(copy, one)
    with pytest.raises(ValueError, match="of the same part and with the same room"):
        its.job(48, reads_tokens=False).stands_as(one)

    a_position, besides = drafts.remembered(its)
    full = drafts.Drafting(its, 96)
    assert full.gives_back == 64 and full.follow(0, text[:70], streams[:70], 70, 5) and len(full.drafts(2)[0]) == 2
    job = full.job
    of_positions = job.keys.nbytes + job.values.nbytes + (job.chose.nbytes if job.chose is not None else 0)
    assert of_positions <= a_position * 96 < of_positions + 96, "a position's keys and values, and its share of its group's key"
    assert full.nbytes - of_positions == besides, "what gives 64 positions back, twice (the record, and where it stood before its guesses), and 66 positions' streams"
    short = drafts.Drafting(its, 96)
    assert short.follow(0, text[:10], streams[:10], 10, 5) and short.nbytes - of_positions < besides
    copied = full.copied()
    assert copied.nbytes == full.nbytes and copied.drafts(2) == full.drafts(2) and copied.job is not full.job
