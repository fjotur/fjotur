"""A layer that looks at its last positions only, kept as that: a job's memory holds, for such a layer, the positions
it looks at and a few to spare, written round a ring. Such a job is set against one that keeps every position
(which is what the spec is set against, here and elsewhere): the same scores and the same keys and values, however
long the passes and however many times round the ring, with jobs sharing a pass, taken back, marked, handed over
and cut in two. What the rows no longer hold is refused in words, by the job and by the C side, never read."""

import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_model  # noqa: E402, I001
import integer_spec  # noqa: E402
from test_gemma4 import VOCAB  # noqa: E402
from test_gemma4_on_the_processor import scores, wanted, written  # noqa: E402, F401
from test_gemma4_whole import tokens  # noqa: E402
from test_integer_forward import lib, loaded, pool, random_weights  # noqa: E402, F401
from test_integer_forward import tokens as words  # noqa: E402
from test_layers_of_their_own_sizes import LAYOUT, of_their_own_sizes  # noqa: E402

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engine import CannotTakeBack, EngineError  # noqa: E402
from fjotur.engines.whole import forward, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Job, Processor  # noqa: E402

WINDOW, ROOM = 5, 384  # what the small model's layers look at, and the positions its file has
TEXT, OTHER = tokens(300, 7), tokens(300, 8)
BACKS = (1, 2, 3, 7)  # positions given back: rows of 5 (no more than is looked at), 6, 7 and 11


@pytest.fixture(scope="module")
def model(written, lib, pool):  # noqa: F811
    """The small Gemma 4 on each build of the C side: two layers that look at their last 5 positions to one that
    looks at all."""
    made = loaded(written, lib, pool)
    assert [at.window for at in made.at] == [WINDOW, WINDOW, 0] * 2 and made.positions == ROOM
    return made


@pytest.fixture(scope="module")
def two_windows(tmp_path_factory, lib, pool):  # noqa: F811
    """A model of three layers, each of its own size: one looks at every position, one at its last 5, one at its last 40."""
    directory = tmp_path_factory.mktemp("two_windows")
    random_weights(directory, heads=LAYOUT[0][0], kv_heads=LAYOUT[0][2])
    torch.manual_seed(0)
    made = of_their_own_sizes(integer_spec.whole_numbers(integer_model.Model(directory), [words(40, seed) for seed in range(10, 16)], run=16)[0])
    made["layout"][:, 5] = (0, 5, 40)
    return loaded(made, lib, pool)


def read(model, job, sizes, text=TEXT):
    """The scores of every position of passes of these sizes, read on from where the job stands."""
    out = []
    for size in sizes:
        given = text[job.read:job.read + size]
        assert len(given) == size
        out.append(model.part(job, tokens=given, wanted=size, scores=True)[1].copy())
    return np.concatenate(out)


def same_memory(model, ring, full, straight=False):
    """What each layer of ``ring`` still has is what ``full``, having read the same, has of those positions: the
    last ones, from the earliest it still has; ``straight``: as many as it has rows for, having only read on."""
    assert ring.read == full.read
    for number in range(model.layers):
        slot = ring.looking[number]
        for mine, theirs in zip(ring.layer(number), full.layer(number), strict=True):
            assert len(mine) == ring.read - int(ring.oldest[slot]) and (not straight or len(mine) == min(ring.read, int(ring.rows[slot])))
            assert np.array_equal(mine, theirs[full.read - len(mine):])


def some(sizes, most=len(TEXT)):
    """Those of the sizes that a text of ``most`` tokens has room for, in order."""
    return [size for at, size in enumerate(sizes) if size and sum(sizes[:at + 1]) <= most]


def test_a_job_has_rows_for_what_its_layers_look_at_and_what_is_given_back(model):
    """Rows of a layer that looks at its last positions: those, less one, and as many as are given back; every
    position's where that is no fewer than the room, where every position is looked at, and where nothing is
    said. The memory taken is those rows."""
    each = [at.kept for at in model.at]
    for back in BACKS:
        job = Job(model, ROOM, gives_back=back)
        assert list(job.rows) == [WINDOW - 1 + back, WINDOW - 1 + back, ROOM] * 2
        assert job.nbytes == 2 * 2 * sum(int(rows) * kept for rows, kept in zip(job.rows, each))
    assert list(Job(model, ROOM).rows) == [ROOM] * 6 and list(model.job(ROOM, every=True).rows) == [ROOM] * 6
    assert list(model.job(ROOM).rows) == [WINDOW - 1 + model.gives_back, WINDOW - 1 + model.gives_back, ROOM] * 2
    assert list(model.job(WINDOW - 1 + model.gives_back).rows) == [WINDOW - 1 + model.gives_back] * 6  # (no fewer than the room: every position)
    assert Job(model, ROOM, gives_back=1).nbytes < model.job(ROOM).nbytes < model.job(ROOM, every=True).nbytes
    assert model.last_only() == [0, 1, 3, 4] and model.last_only(2, 4) == [3]


def test_what_it_gives_is_what_keeping_every_position_gives_however_long_the_passes(model, written):  # noqa: F811
    """Every position's scores and every layer's keys and values, a position at a time, the whole text in one
    pass, and passes one shorter than what is given back, as long, one longer and two longer (the last two more
    than is written before looking: those lie apart while the layer looks), on one thread and on three. The text
    goes 27 to 60 times round the rows. And the scores are the spec's where the window first cuts the text short."""
    full = model.job(ROOM, every=True)
    want = read(model, full, [len(TEXT)])
    reference = integer_spec.Reference(written)
    with torch.no_grad():
        assert np.array_equal(want[:3 * WINDOW], reference.forward(TEXT[:3 * WINDOW], at=list(range(3 * WINDOW))).numpy())
    for threads in (1, 3):
        model.use(threads)
        for back in BACKS:
            ways = ([1] * len(TEXT), [len(TEXT)], [back] * (len(TEXT) // back), [back + 1] * (len(TEXT) // (back + 1)), [back + 2] * (len(TEXT) // (back + 2)),
                    [max(back - 1, 1)] * 60, [2, 100, 1, 1, 90, 3, 40], [3, back + 1, back, back + 1, 1, back + 2, 2 * back + 9, 1, 1, back, 60, WINDOW, WINDOW - 1])
            for sizes in ways:
                ring, beside = Job(model, ROOM, gives_back=back), model.job(ROOM, every=True)
                got = read(model, ring, some(sizes))
                assert np.array_equal(got, want[:len(got)]), (threads, back, sizes[:4])
                read(model, beside, [ring.read])
                same_memory(model, ring, beside, straight=True)
    model.use(1)


def test_jobs_that_share_a_pass_stand_anywhere_round_their_rings(model):
    """Several jobs a position each in one pass, each with rows of its own number and somewhere else round them:
    each gives what a job that keeps every position gives of the same text alone."""
    backs, begun = (1, 2, 3, 7, 1), (0, 3, 11, 26, 40)
    texts = [tokens(120, 20 + at) for at in range(len(backs))]
    jobs = [Job(model, ROOM, gives_back=back) for back in backs]
    got = [[] for _ in jobs]
    for job, text, had in zip(jobs, texts, begun):
        if had:
            got[jobs.index(job)].append(read(model, job, [had], text))
    for _ in range(60):
        rows = model.together(jobs, [text[job.read] for job, text in zip(jobs, texts)], scores=True)[1]
        for at in range(len(jobs)):
            got[at].append(rows[at:at + 1].copy())
    for job, text, mine in zip(jobs, texts, got):
        alone = model.job(ROOM, every=True)
        assert np.array_equal(np.concatenate(mine), read(model, alone, [job.read], text))
        same_memory(model, job, alone)


@pytest.mark.parametrize("back", BACKS)
def test_it_is_taken_back_as_far_as_its_rows_reach_and_no_further(model, back):
    """As many positions as are given back, of the text gone round the rows many times: taken back, and what is
    read after is what a job that keeps every position reads. One more is refused in words and the job stands
    as it stood. Taken back, read on a little and taken back again counts from the furthest it had read. To
    nothing it is always taken back, and begins again. Positions taken back and not read over are remembered
    again."""
    ring, full = Job(model, ROOM, gives_back=back), model.job(ROOM, every=True)
    rows = WINDOW - 1 + back

    def both(doing):
        return doing(ring), doing(full)

    def on(sizes, text):
        mine, theirs = both(lambda job: read(model, job, sizes, text))
        assert np.array_equal(mine, theirs)
        same_memory(model, ring, full)

    on([40], TEXT)
    assert ring.goes_back_to() == 40 - back
    both(lambda job: job.take_back(back))
    on([1] * 3 + [back + 4], OTHER)  # (another text from there on)
    stood = ring.read
    assert ring.goes_back_to() == stood - back
    with pytest.raises(ValueError, match=f"cannot take back {back + 1} of the {stood} tokens read: its layers that look at their last positions only keep those"):
        ring.take_back(back + 1)
    assert ring.read == stood
    on([2], OTHER)
    if back > 2:  # back, on a little, and back again: as far as the furthest it had read allows, and no further
        furthest = ring.read
        both(lambda job: job.take_back(back - 1))
        on([1], TEXT)
        both(lambda job: job.take_back(2))  # (it now stands ``back`` short of the furthest)
        assert ring.read == furthest - back == ring.goes_back_to()
        with pytest.raises(ValueError, match="look at their last positions only"):
            ring.take_back(1)
        on([back + 3], TEXT)
    both(lambda job: job.take_back(min(back, 2)))
    both(lambda job: job.take_back(-min(back, 2)))  # (remembered again)
    on([5], OTHER)
    both(lambda job: job.take_back(job.read))  # to nothing: always
    assert ring.read == 0
    on([3, rows, 1, back], TEXT)
    assert list(ring.oldest) == [ring.read - rows, ring.read - rows, 0] * 2


@pytest.mark.parametrize("back", BACKS)
def test_a_draft_is_rejected_whole_or_in_part_where_it_ends_a_lap(model, back):
    """Once round the rows exactly, nothing has been written over: the job goes back anywhere. And a pass of as many
    positions as are given back that ends where the rows end, the second time round: all of it is taken back, or
    some, and what is read after is what a job that keeps every position reads."""
    rows = WINDOW - 1 + back
    for rejected in sorted({back, max(back - 1, 1), 1}):
        ring, full = Job(model, ROOM, gives_back=back), model.job(ROOM, every=True)
        for job in (ring, full):
            read(model, job, [rows])
        assert ring.goes_back_to() == 0  # once round: every position is still there
        for job in (ring, full):
            job.take_back(rows - 1)
            read(model, job, [rows - 1], OTHER)
            read(model, job, [rows - back], TEXT)
        draft = [read(model, job, [back], OTHER) for job in (ring, full)]  # ... which ends the second lap
        assert ring.read == 2 * rows and np.array_equal(*draft)
        for job in (ring, full):
            job.take_back(rejected)
        after = [read(model, job, [back + 2, 1, 1], TEXT) for job in (ring, full)]
        assert np.array_equal(*after)
        same_memory(model, ring, full)


def test_layers_that_look_at_more_and_at_fewer_keep_rows_of_their_own(two_windows):
    """Two layers that look at their last 5 and their last 40 in one job: each has rows for what it looks at and
    what is given back, the job gives what one that keeps everything gives, and it goes back as far as the layer
    that reaches least: the same for both as they are made, and the one that came with fewer positions where a
    job was handed over."""
    model, text, other = two_windows, words(300, 9), words(300, 10)
    room = model.positions
    full = model.job(room, every=True)
    want = read(model, full, [len(text)], text)
    for back in (1, 4):
        ring, beside = Job(model, room, gives_back=back), model.job(room, every=True)
        assert list(ring.rows) == [room, 4 + back, 39 + back] and ring.nbytes < full.nbytes
        got = read(model, ring, some([1, 1, 50, back, back + 1, 100, 2, back + 2, 45, 60]), text)
        assert np.array_equal(got, want[:len(got)])
        read(model, beside, [ring.read], text)
        same_memory(model, ring, beside, straight=True)
        assert ring.goes_back_to() == ring.read - back
        with pytest.raises(ValueError, match="look at their last positions only"):
            ring.take_back(back + 1)
        for job in (ring, beside):
            job.take_back(back)
        assert np.array_equal(read(model, ring, [7, 1], other), read(model, beside, [7, 1], other))
        same_memory(model, ring, beside)
    came = model.job(room, every=True)  # the middle layer with 2 positions to spare, the last with 6
    full.take_back(100)
    for number, last in ((0, 200), (1, 4 + 2), (2, 39 + 6)):
        came.put(number, *(kept[-last:] for kept in full.layer(number)), 200)
    came.stands_at(200)
    assert list(came.oldest) == [0, 200 - 6, 200 - 45] and came.goes_back_to() == 200 - 2
    with pytest.raises(ValueError, match="cannot take back 3 of the 200 tokens read"):
        came.take_back(3)
    for job in (came, full):
        job.take_back(2)
    assert np.array_equal(read(model, came, [30], other), read(model, full, [30], other))


def test_a_mark_is_gone_back_to_while_the_rows_still_hold_it(model):
    """A job marked, read on and put back where it was marked: as far as its rows reach; past that the mark is
    refused in words and the job stands where it is."""
    back = 3
    ring, full = Job(model, ROOM, gives_back=back), model.job(ROOM, every=True)
    for job in (ring, full):
        read(model, job, [30])
    marks = ring.marked(), full.marked()
    for job, mark in zip((ring, full), marks):
        read(model, job, [back], OTHER)
        job.back_to(mark)
    assert np.array_equal(read(model, ring, [back + 1]), read(model, full, [back + 1]))  # (one more than is given back, read on)
    with pytest.raises(ValueError, match="cannot go back to the 30 tokens read when it was marked"):
        ring.back_to(marks[0])
    assert ring.read == 30 + back + 1
    full.back_to(marks[1])  # (a job that keeps every position goes back to any mark)
    assert full.read == 30
    read(model, full, [back + 1])
    assert np.array_equal(read(model, ring, [4], OTHER), read(model, full, [4], OTHER))  # (and the one refused reads on as if never asked)


def test_the_c_side_refuses_what_the_rows_no_longer_hold(model):
    """A job made to stand where a layer's rows have been written over, without being asked whether it can: the
    pass is refused before anything is read or written, in words by the job and, were that skipped, by the C side."""
    ring = Job(model, ROOM, gives_back=2)
    read(model, ring, [40])
    ring.state.read = 20  # (not ``take_back``: nothing is asked)
    before = ring.keys.copy(), ring.values.copy(), list(ring.oldest)
    with pytest.raises(ValueError, match="cannot read on from the 20 tokens read: its layers that look at their last positions only"):
        model.part(ring, tokens=TEXT[20:21], wanted=1)
    ring.stands_kept = lambda: None
    with pytest.raises(ValueError, match="no room left for these positions"):
        model.part(ring, tokens=TEXT[20:21], wanted=1)
    with pytest.raises(ValueError, match="no room left for these positions"):
        model.part(ring, tokens=TEXT[20:60], wanted=1)
    other = Job(model, ROOM, gives_back=2)
    other.stands_kept = lambda: None
    with pytest.raises(ValueError, match="no room left"):
        model.together([other, ring], [5, 6])
    ring.state.read = 40 - 2 - 1  # (one short of as far back as it reaches)
    with pytest.raises(ValueError, match="no room left for these positions"):
        model.part(ring, tokens=TEXT[37:38], wanted=1)
    ring.state.read = 20
    assert (ring.read, other.read) == (20, 0)
    assert np.array_equal(ring.keys, before[0]) and np.array_equal(ring.values, before[1]) and list(ring.oldest) == before[2]
    ring.state.read = 40 - 2  # as far back as it does reach: it reads on
    del ring.stands_kept
    full = model.job(ROOM, every=True)
    read(model, full, [38])
    assert np.array_equal(read(model, ring, [9]), read(model, full, [9]))


def test_a_layers_last_positions_are_handed_over_and_every_position_is_taken(model):
    """What a job that keeps the last positions has of each layer goes to a job with the same rows, more, fewer
    or one for every position; and what a job that keeps every position has goes to one that keeps the last. Each
    goes on as the job that keeps everything does. A job that took fewer positions than it has rows for goes
    back only as far as what came reaches."""
    full = model.job(ROOM, every=True)
    read(model, full, [60])
    want = read(model, full, [45])

    def taken(source, **how):
        job = Job(model, ROOM, **how)
        for number in range(model.layers):
            job.put(number, *source.layer(number), source.read)
        job.stands_at(source.read)
        return job

    ring = Job(model, ROOM, gives_back=3)
    read(model, ring, [20, 40])
    assert [len(ring.layer(number)[0]) for number in range(model.layers)] == [7, 7, 60] * 2
    full.take_back(45)
    for how in ({"gives_back": 3}, {"gives_back": 7}, {"gives_back": 1}, {}):
        for source in (ring, full):
            job = taken(source, **how)
            assert np.array_equal(read(model, job, [1, 2, 30, 12]), want), how
    short = taken(ring)  # every position has a row, and the last 7 came: back 3 at most
    assert list(short.oldest) == [53, 53, 0] * 2 and short.goes_back_to() == 57
    with pytest.raises(ValueError, match="cannot take back 4 of the 60 tokens read: its layers that look at their last positions only keep those, and"):
        short.take_back(4)
    short.take_back(3)
    full.take_back(3)
    assert np.array_equal(read(model, short, [6], OTHER), read(model, full, [6], OTHER))
    short.take_back(short.read)  # (to nothing, and it is a job that keeps every position again)
    read(model, short, [70])
    assert short.goes_back_to() == 0
    # What does not hold what the next position looks at is not taken: too few positions, or more than were read.
    keys, values = ring.layer(0)
    for number, cut, said in ((0, slice(len(keys) - WINDOW + 2, None), "layer 0 came with 3 of the 60 positions read: it looks at its last 5, so the last 4 at least"),
                              (2, slice(1, None), "layer 2 came with 59 of the 60 positions read: it looks at every one, so all of them")):
        mine = ring.layer(number)
        with pytest.raises(ValueError, match=said):
            Job(model, ROOM).put(number, mine[0][cut], mine[1][cut], 60)
    with pytest.raises(ValueError, match="layer 0 came with 7 of the 6 positions read"):
        Job(model, ROOM).put(0, keys, values, 6)
    least = Job(model, ROOM, gives_back=1)  # the last 4 are enough to read on from
    for number in range(model.layers):
        mine = ring.layer(number)
        least.put(number, *(mine if model.at[number].window == 0 else [kept[-(WINDOW - 1):] for kept in mine]), 60)
    least.stands_at(60)
    assert least.goes_back_to() == 60 and np.array_equal(read(model, least, [45]), want)


def test_a_job_comes_to_stand_as_another_with_the_same_rows(model):
    """A copy of a job that keeps its last positions: it stands as that one does, and is taken back as far."""
    ring, copy, full = Job(model, ROOM, gives_back=3), Job(model, ROOM, gives_back=3), model.job(ROOM, every=True)
    for job in (ring, full):
        read(model, job, [33])
    copy.stands_as(ring)
    assert copy.read == 33 and list(copy.oldest) == list(ring.oldest) and copy.goes_back_to() == 30
    for job in (copy, full):
        job.take_back(3)
    assert np.array_equal(read(model, copy, [20], OTHER), read(model, full, [20], OTHER))
    with pytest.raises(ValueError, match="same part and with the same room"):
        Job(model, ROOM, gives_back=2).stands_as(ring)


def test_an_engine_keeps_the_last_positions_and_says_what_it_gives_back(written, tmp_path):  # noqa: F811
    """On an engine: a job of the small Gemma takes the memory its rows come to, gives what the spec gives after
    long passes and short, is taken back as many positions as the engine says a pass gives back and refused past
    that, in words, standing as it stood; what it remembers is handed over with the last positions of the layers
    that keep those; a fork goes back as far; and the model cut in two reads a long pass."""
    np.savez(tmp_path / "gemma.npz", **written)

    def files(weights):
        return tmp_path / "gemma.npz"

    reference, at = integer_spec.Reference(written), shifts.layouts(written)
    long = tokens(330, 2)
    gives = forward.MOST_TAKEN_BACK
    rows = WINDOW - 1 + gives
    here, other = WholeEngine(files, Processor((2, 3), laid=None), room=ROOM), WholeEngine(files, Processor((2, 3), laid=None), room=ROOM)
    try:
        ref = ChunkRef("gemma")
        here.load(ref)
        other.load(ref)
        assert here.given_back(ref) == gives and here.goes_back(ref) == gives  # of a pass, and of a job at rest
        assert here.keeps_last(ref) == {number: rows for number, layer in enumerate(at) if layer.window} and len(here.keeps_last(ref)) == 4
        for part in (long[:70], long[70:200], long[200:201]):
            out = here.run(ref, "job", tokens=part, last=len(part), with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, long[:201], [200]))
        assert here.job_bytes(ref, "job") == 2 * 2 * sum((rows if layer.window else ROOM) * layer.kv_heads * layer.head for layer in at)
        state = here.export_state(ref, "job")
        assert [tuple(state.layers[n].keys.shape) for n in range(len(at))] == [(1, rows if layer.window else 201, layer.kv_heads, layer.head) for layer in at]
        assert state.tokens_read == 201 and state.nbytes == 2 * 2 * sum((rows if layer.window else 201) * layer.kv_heads * layer.head for layer in at)
        other.import_state(ref, "moved", state)
        read = long[:201]
        for count in (1, 3, gives):  # (the last: as many as a pass gives back, all of them taken back after)
            mine, theirs = (engine.run(ref, job, tokens=long[len(read):len(read) + count], last=count, with_scores=True) for engine, job in ((here, "job"), (other, "moved")))
            read = long[:len(read) + count]
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, list(range(len(read) - count, len(read)))))
        for engine, job in ((here, "job"), (other, "moved")):
            with pytest.raises(CannotTakeBack, match=f"cannot take back {gives + 1} of the {len(read)} tokens read: its layers that look at their last positions only keep those and {gives - 1} more"):
                engine.rewind(ref, job, gives + 1)
            assert engine.tokens_read(ref, job) == len(read)
            engine.rewind(ref, job, gives)
        read = read[:-gives] + tokens(9, 3)
        mine, theirs = (engine.run(ref, job, tokens=read[-9:], last=9, with_scores=True) for engine, job in ((here, "job"), (other, "moved")))
        assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, list(range(len(read) - 9, len(read)))))
        # a fork: as it stands, and taken back as far as the rows reach; no job is left of one asked for further back
        here.fork(ref, "job", "forked", upto=len(read) - 5)
        assert here.tokens_read(ref, "forked") == len(read) - 5
        out = here.run(ref, "forked", tokens=[7, 8], last=2, with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, read[:-5] + [7, 8], [len(read) - 5, len(read) - 4]))
        with pytest.raises(CannotTakeBack, match="look at their last positions only"):
            here.fork(ref, "job", "too far", upto=len(read) - gives - 9 - 1)
        with pytest.raises(EngineError, match="nothing remembered for too far"):
            here.export_state(ref, "too far")
        # what came with a layer's last positions short of what the next position looks at is not taken
        few = type(state.layers[0])(*(type(kept)((1, WINDOW - 2, *kept.shape[2:]), kept.dtype, kept.data[-(WINDOW - 2) * kept.shape[2] * kept.shape[3] * 2:])
                                      for kept in (state.layers[0].keys, state.layers[0].values)))
        with pytest.raises(EngineError, match=r"layer 0: \(1, 3, 2, 8\) in int16, where this engine remembers \(1, 201, 2, 8\) in int16 \(or of its last positions only, 4 of them at least\)"):
            other.import_state(ref, "few", type(state)(state.tokens_read, {**state.layers, 0: few}, state.weights, state.quantization, state.compute_dtype, state.version))
        all_short = type(state)(state.tokens_read, {**state.layers, 2: state.layers[0]}, state.weights, state.quantization, state.compute_dtype, state.version)
        with pytest.raises(EngineError, match="layer 2"):
            other.import_state(ref, "short", all_short)
        for cut in (1, 3, 5):
            front, back = ChunkRef("gemma", Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef("gemma", Part(cut, None, reads_tokens=False, gives_scores=True))
            here.load(front)
            other.load(back)
            assert here.given_back(front) == gives and other.given_back(back) == (gives if cut < 5 else None)  # (the last layer alone looks at every position)
            assert here.goes_back(front) == gives and other.goes_back(back) == (gives if cut < 5 else None)
            assert (sorted(here.keeps_last(front)), sorted(other.keeps_last(back))) == ([n for n in (0, 1, 3, 4) if n < cut], [n for n in (0, 1, 3, 4) if n >= cut])
            job = f"cut {cut}"
            for part in (long[:3], long[3:150], long[150:155], long[155:155 + gives + 1]):
                out = other.run(back, job, hidden=here.run(front, job, tokens=part).hidden, last=len(part), with_scores=True)
            upto = 155 + gives + 1
            assert np.array_equal(scores(out), wanted(reference, long[:upto], list(range(155, upto))))
            here.unload(front)
            other.unload(back)
    finally:
        here.close()
        other.close()


def test_a_device_measures_that_such_a_job_is_not_taken_back_any_number_of_tokens(written, tmp_path):  # noqa: F811
    """What a device says of itself for whoever plans with it: a job on this model is given back the positions of
    a pass and cannot be taken back any number of tokens at any time, but so many from the furthest it has read:
    a front keeps it as it stood when its prompt was read and cuts a kept job back no further (``front._goes_back``)."""
    from fjotur.agent import DeviceAgent
    from fjotur.measure import time_layers

    class Small:
        """The device, with the probe's token numbers brought within this small model's words."""

        def __init__(self, agent):
            self.agent = agent

        def __getattr__(self, name):
            return getattr(self.agent, name)

        def run(self, *args, tokens=None, **kwargs):
            return self.agent.run(*args, tokens=None if tokens is None else [t % VOCAB for t in tokens], **kwargs)

    np.savez(tmp_path / "gemma.npz", **written)
    engine = WholeEngine(lambda weights: tmp_path / "gemma.npz", Processor((2, 3), laid=None), room=ROOM)
    try:
        timing = time_layers(Small(DeviceAgent("d", engine, 2**30)), "gemma", 6, layers=3, repeats=2, warmup=1)
        assert timing.given_back == timing.goes_back == forward.MOST_TAKEN_BACK and not timing.takes_back
        # What a job takes, as whoever places the model weighs it: a layer that keeps its last positions as the most
        # it comes to hold, whatever the text; the layer that looks at every position by the token. The probe's three
        # layers are two of the one sort and one of the other, as the model's six are four and two.
        at = shifts.layouts(written)
        a_position = [2 * 2 * layer.kv_heads * layer.head for layer in at]
        rows = WINDOW - 1 + forward.MOST_TAKEN_BACK
        assert timing.state_bytes == a_position[2] // 3
        assert timing.job_bytes == -(-(a_position[0] + a_position[1]) * rows // 3)
        ref = ChunkRef("gemma")
        engine.load(ref)
        engine.run(ref, "job", tokens=tokens(10, 1))
        held = engine.job_bytes(ref, "job")  # a job of ROOM positions, as the engine gave it room
        weighed = 6 * (timing.state_bytes * ROOM + timing.job_bytes)
        assert held == sum(size * (rows if layer.window else ROOM) for size, layer in zip(a_position, at))
        assert held <= weighed + 6 * ROOM and weighed <= held + 6  # (the same but for what dividing by the layers rounds off)
        assert 6 * sum(a_position) // 6 * ROOM > 2 * held  # (weighed as every layer growing with the text: more than twice that)
    finally:
        engine.close()


def test_a_next_turn_carries_on_from_the_prompt_as_read_taken_back_the_tokens_its_format_ended_it_with(written, tmp_path):  # noqa: F811
    """Through a queue, on the engine: a prompt longer than a layer's rows that ends with four tokens the next turn's
    does not have (as Gemma 4's template ends one where no thinking is asked for). The next turn starts from the
    prompt as it was read, taken back over those, reads only what follows, and writes what a device that
    remembers nothing writes. One whose prompt ended with more than a job at rest goes back reads everything."""
    from fjotur.agent import DeviceAgent
    from fjotur.contract import Slot
    from fjotur.coordinate import generate
    from fjotur.dispatch import HelpTheWaiting
    from fjotur.jobs import JobQueue
    from fjotur.starts import shared

    np.savez(tmp_path / "gemma.npz", **written)
    ref, engines = ChunkRef("gemma"), []

    def device(name):
        engines.append(WholeEngine(lambda weights: tmp_path / "gemma.npz", Processor((2, 3), laid=None), room=ROOM))
        agent = DeviceAgent(name, engines[-1], 2**30)
        agent.assign([Slot("0", 1, None, frozenset({ref}))])
        return agent

    def turn(queue, name, prompt):
        answer = queue.submit(name, prompt, 5)
        return [item[0] for item in answer if isinstance(item, tuple)], answer.reused

    try:
        main, alone = device("main"), device("alone")
        back = main.goes_back(ref)
        assert back == forward.MOST_TAKEN_BACK and WINDOW - 1 + back < 150  # (the prompts go round the rows)
        queue = JobQueue(HelpTheWaiting(), [(main, ref)], 1, keep=4, keep_least=1, goes_back=back)
        for n, (text, ended_with) in enumerate(((TEXT, 4), (OTHER, back + 2))):
            prompt = text[:150] + text[200:200 + ended_with]
            one, _ = turn(queue, f"one {n}", prompt)
            assert one == list(generate([(alone, ref)], f"alone one {n}", prompt, 5))
            then = text[:150] + one + text[280:284]
            two, reused = turn(queue, f"two {n}", then)
            assert two == list(generate([(alone, ref)], f"alone two {n}", then, 5))
            kept = shared(prompt[:-1], then)  # (150, or more where the answer happens to begin as the prompt ended)
            assert len(prompt) - 1 - kept == ended_with - 1 or kept > 150
            assert reused == (kept if len(prompt) - 1 - kept <= back else 0)
            assert reused == (150 if n == 0 else 0) or kept > 150
    finally:
        for engine in engines:
            engine.close()


@pytest.mark.parametrize("core", ["processor", "card"])
def test_what_a_job_holds_of_a_layer_that_keeps_its_last_positions_stops_growing_with_the_text(written, tmp_path, core):  # noqa: F811
    """Of a layer that looks at its last positions only a job keeps those and a pass's more, however long its text:
    what the model says a job holds of each layer says so, and adds up to the jobs the core makes of every part of
    the model, below the length where such a layer stops growing and above it. The layers that look at every
    position go on growing by the position."""
    from test_whole_engine import Told, parts_hold_what_their_layers_come_to

    from fjotur.engines.whole import card

    np.savez(tmp_path / "gemma.npz", **written)
    engine = WholeEngine(lambda weights: tmp_path / "gemma.npz", Processor((2, 3), laid=None) if core == "processor" else Told("cpu", kept=card.computed_again), room=ROOM)
    try:
        whole = engine._source(ChunkRef("gemma")).whole
        windows = [int(whole.at[number].window) for number in range(whole.layers)]
        assert windows == [WINDOW, WINDOW, 0] * 2
        for room in (48, 100, 300, ROOM):
            assert parts_hold_what_their_layers_come_to(whole, room) == whole.layers * (whole.layers + 1) // 2
        at_300, at_all = whole.a_job_holds(300), whole.a_job_holds(ROOM)
        assert [more > less for more, less in zip(at_all, at_300)] == [not window for window in windows]  # only the layers that look at every position hold more
        assert at_300[0] < at_300[2]  # and of a layer that keeps its last positions a long job holds less than of one that keeps all
    finally:
        engine.close()

