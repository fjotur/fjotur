"""A model that bends its scores towards a limit before it gives them out (a file's "cap"), on a processor's core
and its engine, set against the spec.

The core's steps end in the scores before bending, and its best token is the best of those. Whoever gives the
model's scores out gives them bent; a token is drawn from the bent ones, a penalty comes off a bent score, and
where bending made equals of scores that were not, a token stands by its score before bending, then by the lower
number. A small Gemma 4 is read with its own table, and with tables that bend so hard that the best scores of
most positions are one number: there the rule decides nearly every choice, and one that went by tokens' numbers
alone would show.
"""

import ctypes
import dataclasses
import sys
import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_spec  # noqa: E402, I001
from test_gemma4 import VOCAB  # noqa: E402
from test_gemma4_on_the_processor import written  # noqa: E402, F401
from test_gemma4_whole import tokens  # noqa: E402
from test_integer_forward import lib, loaded, pool  # noqa: E402, F401

from fjotur.contract import Allowed, Array, ChunkRef, Sampling  # noqa: E402
from fjotur.engines.whole import card, chance, forward, holds, image, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

SHORT, LONG = tokens(24, 1), tokens(320, 2)
LIMITS = {"as it is written": None, "bent towards 1": 1.0, "bent towards a half": 0.5}


@pytest.fixture(scope="module", params=list(LIMITS))
def bending(request, written):  # noqa: F811
    """The small Gemma 4's file with its own table (a limit of 30, which a small random model's scores are far
    under: nearly nothing is bent), and with tables towards limits its scores pass many times over."""
    limit = LIMITS[request.param]
    return written if limit is None else {**written, "cap": integer_spec.bent_towards(limit)}


def spec_bent(table, raw):
    """A row bent by a table as the spec bends it (its ``Reference.bent``, which reads nothing else of a model)."""
    return integer_spec.Reference.bent(types.SimpleNamespace(cap=torch.from_numpy(np.asarray(table).astype(np.int64))), torch.tensor(raw)).tolist()


def a_set(some, of=VOCAB):
    bits = np.zeros(of, dtype=bool)
    bits[list(some)] = True
    return Array((-(-of // 8),), "uint8", np.packbits(bits, bitorder="little").tobytes())


def by_the_spec(reference, text, sampling, some=None, how_it_stood=False):
    """The token the spec chooses after ``text`` (among ``some``, None: any) as ``sampling`` asks, of a model that
    bends its scores: from the bent ones, less what was written from where it counts; equals by the scores before.
    ``how_it_stood``: with the best of all, its score and the score of the one chosen, as a pass with sets says."""
    with torch.no_grad():
        raw = [int(score) for score in reference.forward(text).reshape(-1).tolist()]
    row = reference.bent(torch.tensor(raw)).tolist()
    wrote = [] if sampling.counted_from is None else text[sampling.counted_from:]
    row = integer_spec.penalized(row, wrote, sampling.presence, sampling.frequency)
    among = None if some is None else integer_spec.allowed_by(a_set(some).data, VOCAB)
    if not sampling.temperature:
        token = integer_spec.best_of(row, among, raw=raw)
    else:
        token = integer_spec.sampled(row, integer_spec.temperature_of(sampling.temperature), integer_spec.drawn(sampling.seed, len(text) - 1), among,
                                     sampling.top_k, sampling.top_p, raw=raw)
    of_all = integer_spec.best_of(row, raw=raw)
    return (token, (of_all, row[of_all], row[token])) if how_it_stood else token


def test_bending_and_choosing_on_rows_full_of_equals_are_the_specs():
    """``chance`` against the spec's own words on rows made for it: scores a step apart where the table makes
    equals of about one in three, scores past the table's end (all one number), the same under 0, and rows of
    anything. Bent, the best, and a draw among the best few or those that carry a share, with sets of allowed
    tokens and penalties: each is the spec's. The rule decides many of them: by numbers alone they come out other."""
    table = integer_spec.bent_towards(30.0)
    bends, drawn, count = chance.bending(table), np.random.default_rng(11), 64
    assert isinstance(bends, chance.Bent) and chance.bending(None) is chance.AS_THEY_ARE
    near = next(i for i in range(20 * 4096, 21 * 4096) if table[i] == table[i + 1] and table[i - 1] < table[i])
    rows = []
    for _ in range(3):
        close = near + drawn.integers(-3, 4, count)
        rows += [close, -close, drawn.integers(-len(table) - 2000, len(table) + 2000, count), len(table) + drawn.integers(-2, 900, count),
                 np.where(drawn.random(count) < 0.5, close, drawn.integers(-9000, near - 4096, count))]
    wrote = [int(n) for n in drawn.integers(0, count, 9)] + [5, 5, 5]
    different, times = np.unique(wrote, return_counts=True)
    decided = dict(best=0, few=0, share=0)
    for number, raw in enumerate(rows):
        raw = raw.astype(np.int32)
        given, before = bends.given(raw), bends.raw(raw)
        assert given.dtype == np.int32 and given.tolist() == spec_bent(table, raw.tolist()) and before is raw
        assert np.array_equal(bends.given(raw.reshape(8, 8)), given.reshape(8, 8))
        for some in (None, sorted(int(n) for n in drawn.choice(count, 20, replace=False)), [int(drawn.integers(count))]):
            allowed = None if some is None else chance.allowed_tokens(a_set(some, count).data, count)
            theirs_allowed = None if some is None else integer_spec.allowed_by(a_set(some, count).data, count)
            step = int(given.max()) - int(np.sort(np.unique(given))[-2]) if len(np.unique(given)) > 1 else 1  # (a penalty that brings the best onto the next)
            for presence, frequency in ((0, 0), (step, 0), (0, 410), (-8192, 123)):
                lower = chance.penalized(given, different, times, presence, frequency)
                theirs = integer_spec.penalized(given.tolist(), wrote, presence, frequency)
                off = chance.costs(different, times, presence, frequency)
                want = integer_spec.best_of(theirs, theirs_allowed, raw=raw.tolist())
                assert chance.best(lower, allowed, raw=before) == want, (number, some, presence, frequency)
                assert chance.one(given, chance.narrowed(0, None, None, None, off), 3, allowed, raw=before) == want
                assert chance.one(lower, None, 3, allowed, raw=before) == want
                decided["best"] += want != chance.best(lower, allowed)
                for temperature in (chance.temperature_of(0.05), chance.temperature_of(1.0), chance.HOTTEST):
                    for few in (None, 1, 2, 3, 7, count, count + 9):
                        for part in (None, chance.top_p_of(0.2), chance.top_p_of(0.4), chance.top_p_of(0.97), 1 << chance.TOP_P):
                            position, seed = int(drawn.integers(0, 500)), int(drawn.integers(0, 2**63))
                            want = integer_spec.sampled(theirs, temperature, integer_spec.drawn(seed, position), theirs_allowed, few, part, raw=raw.tolist())
                            asked = dict(top_k=few, top_p=part)
                            token = chance.chosen(lower[None], temperature, seed, [position], None if allowed is None else [allowed], raw=before[None], **asked)[0]
                            assert token == want, (number, some, presence, frequency, temperature, few, part)
                            assert chance.one(given, chance.narrowed(temperature, seed, few, part, off), position, allowed, raw=before) == want
                            by_numbers = chance.chosen(lower[None], temperature, seed, [position], None if allowed is None else [allowed], **asked)[0]
                            decided["few" if few is not None and few < count else "share"] += token != by_numbers
                    if (presence, frequency) == (0, 0):  # a temperature and a seed alone: every token that weighs stays, and the rule changes nothing
                        token = chance.one(given, (temperature, 7), number, allowed, raw=before)
                        assert token == chance.one(given, (temperature, 7), number, allowed) == integer_spec.sampled(
                            given.tolist(), temperature, integer_spec.drawn(7, number), theirs_allowed, raw=raw.tolist())
    assert min(decided.values()) > 20, decided  # (the scores before bending decided these: or the test would show nothing)


def test_a_table_that_would_put_a_score_above_one_it_was_under_is_refused():
    """The core says which token is best by the scores before bending: that is the model's choice only while the
    table never comes down. One that does, or does not start at nothing, is not read."""
    for wrong in ([0, 5, 4, 9], [1, 2, 3], [], [[0, 1], [2, 3]]):
        with pytest.raises(ValueError, match="starts at 0 and never comes down"):
            chance.bending(np.array(wrong, dtype=np.int32))
    plain, row = chance.AS_THEY_ARE, np.arange(-3, 4, dtype=np.int32)
    assert plain.given(row) is row and plain.raw(row) is None
    flat = chance.bending(np.array([0, 2, 2, 3], dtype=np.int32))
    assert flat.given(np.array([-9, -3, -2, -1, 0, 1, 2, 3, 99])).tolist() == [-3, -3, -2, -2, 0, 2, 2, 3, 3]


def hows(read):
    """Ways a core is told to choose, for a position that has read ``read`` tokens (a penalty goes by them)."""
    different, times = np.unique(read, return_counts=True)
    hot, off = chance.temperature_of(1.3), chance.costs(different, times, 3000, 700)
    return {"a temperature and a seed": (hot, 987654321012), "the best few": chance.narrowed(hot, 5, 2, None, None),
            "a share": chance.narrowed(chance.temperature_of(2.0), 4, None, chance.top_p_of(0.3), None), "the best": None,
            "the best, less what was written": chance.narrowed(0, None, None, None, off), "all of it": chance.narrowed(hot, 77, 3, chance.top_p_of(0.8), off)}


def spec_of(reference, raw, how, position):
    """What the spec chooses from a position's scores before bending, told as a core is (``hows``)."""
    raw = [int(n) for n in raw]
    row = reference.bent(torch.tensor(raw)).tolist()
    if how is None:
        return integer_spec.best_of(row, raw=raw)
    temperature, seed, top_k, top_p, off = how if len(how) == 5 else (*how, None, None, None)
    if off is not None:
        for token, cost in zip(*off):
            row[int(token)] -= int(cost)
    if not temperature:
        return integer_spec.best_of(row, raw=raw)
    return integer_spec.sampled(row, temperature, integer_spec.drawn(seed, position), None, top_k, top_p, raw=raw)


def test_the_core_draws_from_the_bent_scores_and_gives_those_before(bending, lib, pool, tmp_path, request):  # noqa: F811
    """A pass of the core gives the scores its steps end in, which are the spec's before bending, and the token
    it chooses is the spec's from the bent ones: many positions in a call, several jobs in a pass, and from the
    model laid out in a file, which has the table with it."""
    reference = integer_spec.Reference(bending)
    model = loaded(bending, lib, pool)
    assert np.array_equal(model.bends.table, bending["cap"]) and lib.model_bends(ctypes.byref(model.model))
    image.write(model, tmp_path / "laid.img", holds.of(bending))
    mapped = forward.Mapped(lib, tmp_path / "laid.img", (1, 2))
    for piece in (*range(mapped.layers), "table", "scores"):
        mapped.hold(piece)
    assert np.array_equal(mapped.bends.table, bending["cap"]) and mapped.unlike(model) is None and lib.model_bends(ctypes.byref(mapped.model))
    with torch.no_grad():
        want = reference.forward(SHORT, at=list(range(len(SHORT)))).numpy()
        ties = sum(int((reference.bent(torch.from_numpy(row)) == reference.bent(torch.from_numpy(row)).max()).sum()) > 1 for row in want)
        assert (ties > len(SHORT) // 4) == ("bent towards" in request.node.callspec.id), ties  # (where the table bends hard, equals at the top are common)
        other = [tokens(length, 60 + length) for length in (5, 9, 12)]
        ends = [reference.forward(text)[0].numpy() for text in other]
    differ = 0
    for there in (model, mapped):
        for name in hows(()):
            job = there.job(64)
            how = [hows(SHORT[:at + 1])[name] for at in range(len(SHORT))]
            chosen, rows = there.part(job, tokens=SHORT, wanted=len(SHORT), scores=True, chance=how if name != "the best" else None)
            assert np.array_equal(rows, want), name
            assert chosen == [spec_of(reference, want[at], how[at], at) for at in range(len(SHORT))], name
            differ += chosen != [spec_of(types.SimpleNamespace(bent=lambda scores: scores), want[at], how[at], at) for at in range(len(SHORT))]
            jobs = [there.job(64) for _ in other]
            for one, text in zip(jobs, other):
                there.part(one, tokens=text[:-1])
            each = [hows(text)[name] for text in other]
            chosen, rows = there.together(jobs, [text[-1] for text in other], scores=True, chance=each)
            assert np.array_equal(rows, np.stack(ends)) and chosen == [spec_of(reference, row, how, len(text) - 1) for row, how, text in zip(ends, each, other)], name
        given = np.ascontiguousarray(want, dtype=np.int32)
        lib.bent(ctypes.byref(there.model), given.ctypes.data, given.size)
        assert np.array_equal(given, reference.bent(torch.from_numpy(want)).numpy())  # (as a device without the file of numbers bends them)
    assert differ > 0  # (bending changed what was chosen: even the model's own table, which moves these scores a few steps)
    plain = loaded({key: value for key, value in bending.items() if key != "cap"}, lib, pool)
    assert plain.bends is chance.AS_THEY_ARE and not lib.model_bends(ctypes.byref(plain.model)) and "cap_count" in mapped.unlike(plain)
    given = np.ascontiguousarray(want, dtype=np.int32)
    lib.bent(ctypes.byref(plain.model), given.ctypes.data, given.size)
    assert np.array_equal(given, want)
    mapped.close()


NARROWED = {
    "the best": Sampling(),
    "a temperature and a seed": Sampling(1.3, seed=987654321012),
    "the best few and a share": Sampling(1.5, seed=31337, top_k=5, top_p=58982),
    "a share alone": Sampling(2.0, seed=4, top_p=20000),
    "the best, less what was written": Sampling(presence=3000, frequency=700, counted_from=9),
    "all of it": Sampling(1.5, seed=77, top_k=3, top_p=52429, presence=3000, frequency=700, counted_from=9),
}


@pytest.mark.parametrize("there", ["loaded", "mapped"])
@pytest.mark.parametrize("asked", list(NARROWED))
def test_an_engine_chooses_and_gives_scores_as_the_spec_does(bending, tmp_path, asked, there):
    """Through the engine, where a device is asked: a token at a time, with sets of allowed tokens at some
    positions (chosen in the engine, from the core's scores) and without (chosen by the core), read again in one
    pass, written by ``generate`` alone and sharing passes. The scores given out are the bent ones."""
    np.savez(tmp_path / "gemma.npz", **bending)
    if there == "mapped":
        core = Processor((1, 1))
        image.lay(core, tmp_path / "gemma.npz")
        core.close()
    whole = WholeEngine(lambda weights: tmp_path / "gemma.npz", Processor((1, 2), **({"laid": None} if there == "loaded" else {})), room=128)
    try:
        reference, sampling, ref, made = integer_spec.Reference(bending), NARROWED[asked], ChunkRef("gemma"), np.random.default_rng(8)
        whole.load(ref)
        assert isinstance(whole._models[("gemma", "", "", "base")].whole, forward.Mapped if there == "mapped" else forward.Whole)
        prompt = list(LONG[:9])
        sets = [None, None, sorted(int(n) for n in made.choice(VOCAB, 40, replace=False)), None, None, sorted(int(n) for n in made.choice(VOCAB, 12, replace=False)), None, None]
        text, wrote, feed = list(prompt), [], prompt
        for some in sets:
            out = whole.run(ref, "a token at a time", tokens=feed, sampling=sampling, allowed=None if some is None else Allowed((a_set(some),), (0,)), with_scores=True)
            token, stood = by_the_spec(reference, text, sampling, some, how_it_stood=True)
            assert out.tokens[0] == token and out.unmasked == (None if some is None else (stood,)), (len(text), some)
            with torch.no_grad():
                bent = reference.bent(reference.forward(text)).numpy().astype(np.float32) / 4096.0
            assert np.array_equal(np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape), bent)
            wrote.append(token)
            text.append(token)
            feed = [token]
        table = tuple(a_set(some) for some in sets if some is not None)
        again = whole.run(ref, "read again", tokens=text[:-1], last=len(sets), sampling=sampling, allowed=Allowed(table, (None, None, 0, None, None, 1, None, None)), with_scores=True)
        assert list(again.tokens) == wrote
        free = list(prompt)
        for _ in range(10):
            free.append(by_the_spec(reference, free, sampling))
        alone = free[len(prompt):]
        assert list(whole.generate(ref, "written", prompt, 10, sampling)) == alone
        assert list(whole.generate(ref, "written beside others", prompt, 10, sampling, shared=True)) == alone
        assert list(whole.run(ref, "in one pass", tokens=free[:-1], last=10, sampling=sampling).tokens) == alone
        # several jobs writing in one pass, each its own way
        ways = [sampling, Sampling(0.4, seed=1), Sampling(), Sampling(1.2, seed=12, top_k=2)]
        texts = [list(LONG[at * 7:at * 7 + 6 + at]) for at in range(len(ways))]
        last = {f"together {at}": whole.run(ref, f"together {at}", tokens=start, sampling=way).tokens[0] for at, (way, start) in enumerate(zip(ways, texts)) if way.counted_from is None}
        reads = {job: [*texts[int(job.split()[-1])], token] for job, token in last.items()}
        for _ in range(5):
            answers = whole._write_together(ref, {job: (read[-1], ways[int(job.split()[-1])]) for job, read in reads.items()})
            for job, read in reads.items():
                assert answers[job] == by_the_spec(reference, read, ways[int(job.split()[-1])]), job
                read.append(answers[job])
    finally:
        whole.close()


def test_what_does_not_bend_scores_says_so(written, monkeypatch):  # noqa: F811
    """A card's core gives scores out as its steps end in them: a file with the table is refused there, whatever
    else it is; and a layer for guessing at tokens to come is not opened for a model that bends its scores."""
    assert forward.COMPUTES.capped and not card.COMPUTES.capped
    with pytest.raises(ValueError, match="'cap'"):  # (a core that computed everything else of the file, and not this)
        shifts.of(written, dataclasses.replace(forward.COMPUTES, capped=False))
    with pytest.raises(ValueError):
        card.Card("cpu", kept=None).open(written)
    core = Processor((1, 1), laid=None)
    monkeypatch.setattr(shifts, "entering_said", lambda arrays: object())  # (numbers that say they are such a layer: no model that bends its scores has one)
    try:
        with pytest.raises(ValueError, match="a layer for guessing of a model that bends its scores"):
            core.guessing({}, core.open(written), written)
    finally:
        core.close()
