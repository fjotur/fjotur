"""A model that bends its scores towards a limit before it gives them out (a file's "cap"), on a card's core and
an engine that has one, set against the spec.

A card's core ends in the scores before bending, as a processor's does, and its best token is the best of those.
A token drawn on the card is drawn from the bent ones: the table is on the device with what turns the stream into
scores, a penalty comes off a bent score there, and where bending made equals of scores that were not, a token
stands by its score before bending, then by the lower number. A bent score, the score before and a token's place
do not go into one 64-bit number, so the best few of such a row are found on the card by bent score, with every
token that scores as the last of them does, and the machine puts those in order.

The choosing is set against the machine's (``chance``, which ``test_scores_bent_before_they_are_given`` sets
against the spec's own words) on rows made for it, and a small Gemma 4 and a model of the first kind of attention
are read with tables that bend so hard that the best scores of most positions are one number.
"""

import sys
import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_model  # noqa: E402, I001
import integer_spec  # noqa: E402
from test_gemma4 import VOCAB  # noqa: E402
from test_gemma4_on_the_processor import written  # noqa: E402, F401
from test_gemma4_whole import tokens  # noqa: E402
from test_integer_forward import CARDS, cards_core, random_weights, read_on_a_card_as_the_reference_reads  # noqa: E402
from test_integer_forward import tokens as first_kind_tokens  # noqa: E402
from test_scores_bent_before_they_are_given import LONG, NARROWED, SHORT, a_set, bending, by_the_spec, hows, spec_of  # noqa: E402, F401

from fjotur.contract import Allowed, ChunkRef, Sampling  # noqa: E402
from fjotur.engines.whole import card, chance, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402

DEVICES = ["step by step"] + (["on a card, step by step"] if torch.cuda.is_available() else [])


def asked_of(count, read, made):
    """Ways a card is told to choose from a row of ``count`` scores, for a position that has read ``read``."""
    different, times = np.unique(read, return_counts=True)
    seed = lambda: int(made.integers(0, 2**63))  # noqa: E731
    cold, warm, hot = chance.temperature_of(0.05), chance.temperature_of(1.0), chance.HOTTEST
    ways = [(warm, seed()), (cold, seed()), chance.narrowed(0, None, None, None, None), chance.narrowed(warm, seed(), None, None, None)]
    for off in (None, chance.costs(different, times, 0, 410), chance.costs(different, times, -8192, 123), chance.costs(different, times, 4096, 0)):
        ways.append(chance.narrowed(0, None, None, None, off))
        ways.append(chance.narrowed(hot, seed(), None, None, off))
        for few in (1, 2, 3, 7, count - 1, count, count + 9):
            ways.append(chance.narrowed(warm, seed(), few, None, off))
            ways.append(chance.narrowed(cold, seed(), few, chance.top_p_of(0.4), off))
        for share in (chance.top_p_of(0.2), chance.top_p_of(0.97), 1 << chance.TOP_P):
            ways.append(chance.narrowed(hot, seed(), None, share, off))
    return ways


@pytest.mark.parametrize("how", DEVICES)
def test_a_card_chooses_from_rows_full_of_equals_as_the_machine_does(how):
    """``Card.drawn`` against ``chance`` on rows made for it: scores a step apart where the table makes equals
    of about one in three, scores past the table's end (all one number), the same under 0, and rows of anything;
    with and without what was written taken off, the best, the best few (at, under and over the row's length),
    a share, and both. The rule decides many of them: by tokens' numbers alone they come out other. And rows
    where more tokens tie with the last of the few than the card hands over, which go to the machine whole."""
    device, t = cards_core(how), torch
    table = integer_spec.bent_towards(30.0)
    bends, there, made, count = chance.bending(table), card.BentThere(t.from_numpy(table.astype(np.int64)).to(device.device)), np.random.default_rng(11), 64
    near = next(i for i in range(20 * 4096, 21 * 4096) if table[i] == table[i + 1] and table[i - 1] < table[i])
    rows = []
    for _ in range(3):
        close = near + made.integers(-3, 4, count)
        rows += [close, -close, made.integers(-len(table) - 2000, len(table) + 2000, count), len(table) + made.integers(-2, 900, count),
                 np.where(made.random(count) < 0.5, close, made.integers(-9000, near - 4096, count))]
    rows = np.stack(rows).astype(np.int64)
    on_device = t.from_numpy(rows).to(device.device)
    assert t.equal(there.given(on_device).cpu(), t.from_numpy(bends.given(rows).astype(np.int64))) and there.raw(on_device) is on_device
    assert t.equal(on_device.cpu(), t.from_numpy(rows))  # (bending leaves the scores before as they were)
    assert card.AS_THEY_LIE.given(on_device) is on_device and card.AS_THEY_LIE.raw(on_device) is None
    each, decided, by_kind = [], dict(best=0, few=0), {}
    for number, raw in enumerate(rows):
        read = [int(n) for n in made.integers(0, count, 9)] + [5, 5, 5]
        for way in asked_of(count, read, made):
            each.append((number, way, int(made.integers(0, 500))))
    order = made.permutation(len(each))  # (ways of every kind side by side in a call, as jobs sharing a pass have them)
    for start in range(0, len(order), 37):
        some = [each[at] for at in order[start:start + 37]]
        which = t.tensor([number for number, _, _ in some], device=device.device)
        got = device.drawn(on_device[which], [way for _, way, _ in some], [position for _, _, position in some], there)
        plain = device.drawn(on_device[which], [way for _, way, _ in some], [position for _, _, position in some])
        for (number, way, position), token, unbent in zip(some, got, plain):
            raw = rows[number].astype(np.int32)
            want = chance.one(bends.given(raw), way, position, raw=raw)
            assert token == want, (how, number, way[:4], position)
            assert unbent == chance.one(raw, way, position), (how, number, way[:4])
            if len(way) == 5:
                kind = "best" if not way[0] else "few" if way[2] is not None and way[2] < count else None
                if kind:
                    decided[kind] += want != chance.one(bends.given(raw), way, position)
                by_kind[(not way[0], way[2] is not None, way[3] is not None, way[4] is not None)] = True
    assert min(decided.values()) > 20, decided  # (the scores before bending decided these: or the test would show nothing)
    assert len(by_kind) >= 10, by_kind
    # more equals at the last of the few than a card hands over; and more "best few" than it finds
    wide = card.NEAR_ON_CARD + 900
    flat = np.concatenate([len(table) + made.integers(0, 5000, wide - 3), made.integers(0, 4096, 3)]).astype(np.int64)[made.permutation(wide)]
    mixed = np.concatenate([near + made.integers(-3, 4, wide // 2), made.integers(-9000, 9000, wide - wide // 2)]).astype(np.int64)
    for raw in (flat, mixed):
        ways = [chance.narrowed(chance.temperature_of(1.0), int(made.integers(0, 2**63)), few, share, None)
                for few in (1, 5, card.FEW_ON_CARD, card.FEW_ON_CARD + 1) for share in (None, chance.top_p_of(0.5))] + [chance.narrowed(0, None, None, None, None)]
        got = device.drawn(t.from_numpy(np.stack([raw] * len(ways))).to(device.device), ways, list(range(len(ways))), there)
        assert got == [chance.one(bends.given(raw.astype(np.int32)), way, at, raw=raw.astype(np.int32)) for at, way in enumerate(ways)]
    assert int((bends.given(flat.astype(np.int32)) == table[-1]).sum()) > card.NEAR_ON_CARD


def chooses_as_the_spec(model, reference, text, others, tokens_of):
    """A pass of a card's core gives the scores its steps end in, which are the spec's before bending, and the
    token it chooses is the spec's from the bent ones: many positions in a call, and several jobs in a pass.
    Returns how many of the calls chose otherwise than they would have from scores given out as they are."""
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
        ends = [reference.forward(other)[0].numpy() for other in others]
    differ = 0
    for name in hows(()):
        job = model.job(64)
        how = [hows(text[:at + 1])[name] for at in range(len(text))]
        chosen, rows = model.part(job, tokens=text, wanted=len(text), scores=True, chance=how if name != "the best" else None)
        assert np.array_equal(rows, want), name
        assert chosen == [spec_of(reference, want[at], how[at], at) for at in range(len(text))], name
        differ += chosen != [spec_of(types.SimpleNamespace(bent=lambda scores: scores), want[at], how[at], at) for at in range(len(text))]
        assert model.part(model.job(64), tokens=text, wanted=len(text), chance=how if name != "the best" else None) == chosen, name  # (asked for no scores)
        jobs = [model.job(64) for _ in others]
        for one, other in zip(jobs, others):
            model.part(one, tokens=other[:-1], wanted=0)
        each = [hows(other)[name] for other in others]
        chosen, rows = model.together(jobs, [other[-1] for other in others], scores=True, chance=each)
        assert np.array_equal(rows, np.stack(ends)) and chosen == [spec_of(reference, row, way, len(other) - 1) for row, way, other in zip(ends, each, others)], name
    return differ


@pytest.mark.parametrize("how", CARDS)
def test_a_cards_core_draws_from_the_bent_scores_and_gives_those_before(bending, how, request):  # noqa: F811
    """The small Gemma 4 with its own table, and with tables that make equals of most positions' best scores, each
    way a card's core can go: the model's pieces take the room worked out for them, the table among them; the
    scores are the spec's before bending; and each way of choosing gives the spec's token."""
    reference = integer_spec.Reference(bending)
    model = cards_core(how).open(bending)
    assert isinstance(model.bends, chance.Bent) and np.array_equal(model.bends.table, bending["cap"]) and card.COMPUTES.capped
    without = cards_core(how).open({key: value for key, value in bending.items() if key != "cap"})
    assert without.bends is chance.AS_THEY_ARE and without._bends_there() is card.AS_THEY_LIE
    assert model.room_for("scores") - without.room_for("scores") == 8 * len(bending["cap"]) and model._choosing(1) > without._choosing(1)
    read_on_a_card_as_the_reference_reads(model, reference, how, tokens=tokens)
    assert isinstance(model._bends_there(), card.BentThere) and len(model.kept["scores"]["bent"]) == len(bending["cap"])
    differ = chooses_as_the_spec(model, reference, SHORT, [tokens(length, 60 + length) for length in (5, 9, 12)], tokens)
    assert differ > 0  # (bending changed what was chosen: even the model's own table, which moves these scores a few steps)


@pytest.fixture(scope="module")
def first_kind_bent(tmp_path_factory):
    """A model of the first kind of attention, its layers alike (what a card's kernels take), with a table that
    bends its scores hard."""
    directory = tmp_path_factory.mktemp("first_kind_bent")
    random_weights(directory)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(directory), [first_kind_tokens(40, seed) for seed in range(10, 16)], run=16)[0]
    assert "cap" not in arrays
    with torch.no_grad():  # a limit its best scores pass several times over: there the table makes one number of them
        best = integer_spec.Reference(arrays).forward(first_kind_tokens(24, 1), at=list(range(24))).amax(dim=-1)
    return {**arrays, "cap": integer_spec.bent_towards(float(best.median()) / 4096.0 / 6.0)}


@pytest.mark.parametrize("how", CARDS)
def test_a_model_the_cards_kernels_take_draws_from_its_bent_scores_too(first_kind_bent, how):
    """Bending is of the scores a pass ends in, whatever computed them: a model of layers alike, which a card
    with kernels reads by them (jobs' memory where it lies, runs of small steps as one kernel), chooses as the
    spec does from scores bent by a table."""
    reference = integer_spec.Reference(first_kind_bent)
    model = cards_core(how).open(first_kind_bent)
    its_own = how.startswith("memory where it lies") or how in ("recorded", "on a card, step by step")  # (the ways that have the card's own kernels)
    assert isinstance(model.bends, chance.Bent) and (model.lies is not None) == its_own
    read_on_a_card_as_the_reference_reads(model, reference, how, tokens=first_kind_tokens)
    text = first_kind_tokens(24, 1)
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text))))
    assert sum(int((reference.bent(row) == reference.bent(row).max()).sum()) > 1 for row in want) > len(text) // 4  # (equals at the top are common)
    assert chooses_as_the_spec(model, reference, text, [first_kind_tokens(length, 60 + length) for length in (5, 9, 12)], first_kind_tokens) > 0


@pytest.mark.parametrize("how", ["step by step", "passes kept"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("asked", list(NARROWED))
def test_an_engine_with_a_card_chooses_and_gives_scores_as_the_spec_does(bending, tmp_path, asked, how):  # noqa: F811
    """Through the engine, where a device is asked: a token at a time, with sets of allowed tokens at some
    positions (chosen in the engine, from the core's scores) and without (chosen by the core, on the card), read
    again in one pass, written by ``generate`` alone and sharing passes. The scores given out are the bent ones."""
    np.savez(tmp_path / "gemma.npz", **bending)
    whole = WholeEngine(lambda weights: tmp_path / "gemma.npz", cards_core(how), room=128)
    try:
        reference, sampling, ref, made = integer_spec.Reference(bending), NARROWED[asked], ChunkRef("gemma"), np.random.default_rng(8)
        whole.load(ref)
        assert type(whole._models[("gemma", "", "", "base")].whole) is card.OnCard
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


def test_a_table_that_comes_down_and_a_layer_for_guessing_are_refused_on_a_card(written, monkeypatch):  # noqa: F811
    """A table that put a score above one it was under is refused when the model is opened, as on a processor; and
    a layer for guessing at tokens to come is not opened for a model that bends its scores."""
    device = card.Card("cpu", kept=None)
    with pytest.raises(ValueError, match="starts at 0 and never comes down"):
        device.open({**written, "cap": np.array([0, 3, 2], dtype=np.int32)})
    model = device.open(written)
    monkeypatch.setattr(shifts, "entering_said", lambda arrays: object())  # (numbers that say they are such a layer: no model that bends its scores has one)
    with pytest.raises(ValueError, match="a layer for guessing of a model that bends its scores"):
        device.guessing({}, model, written)
