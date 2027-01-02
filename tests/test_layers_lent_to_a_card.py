"""The processor's layers lent to a card for the long passes (``card_lent``): the numbers are the processor's own,
whichever way a pass goes; without a card, by the card's core on this processor."""

import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
if sys.platform == "win32":  # (the kernels' text is compiled for this processor by a compiler found here)
    pytest.skip("the kernels of a card's core are not compiled for a processor on Windows here", allow_module_level=True)

from fjotur.engines.whole import card_lent  # noqa: E402
from fjotur.engines.whole import forward as core  # noqa: E402
from test_integer_forward import FROM_TEXT, cards_core, tokens  # noqa: E402
from test_runs_of_steps_as_kernels_on_a_processor import exported_experts_with_offsets  # noqa: E402, F401

LEAST = 16  # a pass of so many positions goes by the card in these tests


@pytest.fixture(scope="module")
def cores(exported_experts_with_offsets):
    """The small mixture of experts on the processor's core, every layer held; and what opens the same model as a
    card's core that keeps no pass (a new one each time: nothing of its layers held)."""
    arrays = exported_experts_with_offsets
    processor = core.Processor(threads=(2, 2), laid=None)
    own = processor.open(arrays)
    for piece in ["table", *range(own.layers), "scores"]:
        own.hold(piece)
    yield own, lambda: cards_core(FROM_TEXT + ", step by step").open(arrays), arrays


def passed(whole, own, first, last, texts, room=400):
    """A job read in the passes ``texts`` (each a stream of its own): the stream after each, and what every layer
    remembers at the end. The stream that enters is what the layers before leave of some tokens."""
    before = own.job(room, 0, first, True, False) if first else None
    job = whole.job(room, first, last, False, False)
    streams = []
    for text in texts:
        entering = np.asarray(own.part(before, tokens=text))
        streams.append(np.asarray(whole.part(job, hidden=entering)).copy())
    return streams, [np.asarray(numbers).copy() for layer in range(first, last) for numbers in job.layer(layer)]


def same(one, other) -> bool:
    return len(one) == len(other) and all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(one, other))


KEPT = {"copied": lambda arrays: card_lent.Copies(), "from the file's own arrays": lambda arrays: card_lent.FromFile(arrays, threads=2, least=1)}


@pytest.mark.parametrize("kept", list(KEPT))
@pytest.mark.parametrize("lent", [(1, 4), (1, 3), (2, 3)])
def test_layers_lent_to_a_card_leave_what_the_processor_leaves(cores, lent, kept):
    """A long pass, a token, another long pass after what was read, a pass just under the least and one of exactly
    the least: the stream after each and what every layer remembers at the end are the processor's, to the bit. The
    long ones went by the card and the others by the processor, and layers of the same shapes took turns in one
    place. So with the lent layers' numbers copied, and with a place filled from the file's own arrays."""
    own, opened, arrays = cores
    first, last = lent
    assert own.layers >= 4
    whole = card_lent.Lent(own, opened(), first, last, LEAST, KEPT[kept](arrays))
    assert not whole.went and 1 <= len(whole.places) <= last - first
    texts = [tokens(150, 5), tokens(1, 6), tokens(90, 7), tokens(LEAST - 1, 8), tokens(LEAST, 9)]
    want, want_kept = passed(own, own, first, last, texts)
    got, got_kept = passed(whole, own, first, last, texts)
    assert same(got, want) and same(got_kept, want_kept)
    assert got[0].dtype == np.int32 and got[0].shape == (150, own.stream_width) and np.abs(got[0]).max() > 0
    assert whole.went["by the card"] == 3 and whole.went["by the processor"] == 2 and not whole.went["by the processor, the card having no room"]
    if len(whole.places) < last - first:  # (layers that share a place were written into it in their turn)
        assert whole.went["layers written into their places"] >= 3


def test_lending_leaves_the_models_numbers_as_they_were(cores):
    """Layers written over one another in their places, the arrays the model was opened from are what they were:
    the processor's layers read them, and a core that computes in the machine's own memory may hold those very
    arrays."""
    own, opened, arrays = cores
    before = {name: np.array(arrays[name]) for name in arrays.keys()}
    whole = card_lent.Lent(own, opened(), 1, 4, LEAST, card_lent.Copies())
    passed(whole, own, 1, 4, [tokens(40, 21), tokens(40, 22)])
    assert whole.went["layers written into their places"] >= 2
    assert all(np.array_equal(arrays[name], numbers) for name, numbers in before.items())


def test_the_lent_layers_of_the_same_shapes_share_a_place(cores):
    """The model's layers that keep a matrix are of the same shapes: lent together they lie in one place, which
    holds what one of them holds; the copies kept in the machine's memory are of every one."""
    own, opened, arrays = cores
    lender = opened()
    whole = card_lent.Lent(own, lender, 1, 3, LEAST, card_lent.Copies())
    assert len(whole.places) == 1 and whole.places[0].nbytes > 0 and whole.copies.nbytes == 2 * whole.places[0].nbytes
    assert sorted(piece for piece in lender.kept if isinstance(piece, int)) == [1, 2]


def test_what_the_file_holds_of_a_lent_layer_is_not_copied(cores):
    """Kept as ``FromFile`` keeps them, the lent layers' experts (most of what a layer holds) are the file's own
    arrays and no copy of them is made; what is copied and what is the file's come to all the layers hold."""
    own, opened, arrays = cores
    copied = card_lent.Lent(own, opened(), 1, 3, LEAST, card_lent.Copies()).copies
    kept = card_lent.Lent(own, opened(), 1, 3, LEAST, card_lent.FromFile(arrays, threads=2, least=1)).copies
    assert kept.from_file > copied.nbytes // 4 and kept.nbytes + kept.from_file == copied.nbytes
    assert card_lent.FromFile(arrays, least=1 << 40).from_file == 0


def test_a_pass_the_card_has_no_room_for_is_the_processors_and_the_job_is_as_it_was(cores):
    """The card refusing a lent layer its job in the middle of a pass (no memory left): the pass is read by the
    processor from where the job stood, with the same numbers, and is counted as one that could not be lent."""
    own, opened, arrays = cores
    lender = opened()
    whole = card_lent.Lent(own, lender, 1, 4, LEAST, card_lent.Copies())
    texts = [tokens(60, 11), tokens(80, 12)]
    want, want_kept = passed(own, own, 1, 4, texts)
    job_of, made = lender.job, []

    def refusing(room, first, last, *rest):
        made.append(first)
        if len(made) == 5:  # the second pass's second layer
            raise MemoryError("the card has no memory of its own left for another job")
        return job_of(room, first, last, *rest)

    lender.job = refusing
    got, got_kept = passed(whole, own, 1, 4, texts)
    assert made == [1, 2, 3, 1, 2] and same(got, want) and same(got_kept, want_kept)
    assert whole.went["by the card"] == 1 and whole.went["by the processor, the card having no room"] == 1 and "no memory" in whole.last_refused
    assert not lender.jobs  # (no job of a lent layer is left on the card)


def test_a_lent_layer_that_lies_wrong_in_its_place_is_refused_as_the_layers_are_lent(cores):
    """A layer that reaches its place with one number changed on the way: nothing is lent, in words that name the
    layer. (The number is one of the largest tensor's: an expert's weight, which a few positions need not read.)"""
    own, opened, arrays = cores

    class OnceOff(card_lent.Copies):
        filled = 0

        def fill(self, number, into):
            super().fill(number, into)
            self.filled += number == 2
            if number == 2 and self.filled == 1:
                largest = max(into.values(), key=lambda each: each.numel())
                largest.reshape(-1)[7] += 1

    with pytest.raises(RuntimeError, match="layer 2 does not lie in its place on this card as its numbers are kept"):
        card_lent.Lent(own, opened(), 1, 3, LEAST, OnceOff())


def test_a_lent_layer_kept_with_another_layers_numbers_is_refused_as_the_layers_are_lent(cores):
    """Copies that give, for one layer, the numbers of the layer before it (which is of the same shapes): they lie
    in the place as they are kept, and the layer does not give the processor's stream."""
    own, opened, arrays = cores

    class OfAnother(card_lent.Copies):
        def fill(self, number, into):
            super().fill(1 if number == 2 else number, into)

    with pytest.raises(RuntimeError, match="layer 2, lent, does not give what the processor gives"):
        card_lent.Lent(own, opened(), 1, 3, LEAST, OfAnother())


def test_a_card_wrong_only_with_a_stream_that_lies_on_it_is_refused_as_the_layers_are_lent(cores):
    """A long pass hands a lent layer the stream where the layer before left it on the card, which is another way
    into the card's core than a stream from the machine's memory: a card whose core is right by the one and wrong
    by the other lends nothing, and says by which."""
    own, opened, arrays = cores
    lender = opened()
    part = lender.part

    def wrong_where_it_lies(job, tokens=None, hidden=None, **how):
        left = part(job, tokens=tokens, hidden=hidden, **how)
        return left + 1 if torch.is_tensor(hidden) else left

    lender.part = wrong_where_it_lies
    with pytest.raises(RuntimeError, match="layer 1, lent, does not give what the processor gives .the stream given where it lies on the card"):
        card_lent.Lent(own, lender, 1, 3, LEAST, card_lent.Copies())


def test_every_job_made_on_the_card_for_a_lent_layer_is_said_to_be_gone(cores):
    """A lent layer's job on the card is for one pass: the card is told it is gone as the layer is done, in a pass
    that goes through and in one the card stops for want of memory alike (a card that keeps passes holds a seat
    for a job until it is told)."""
    own, opened, arrays = cores
    lender = opened()
    whole = card_lent.Lent(own, lender, 1, 4, LEAST, card_lent.Copies())
    job_of, made, gone = lender.job, [], []

    def watched(room, first, last, *rest):
        made.append(first)
        if len(made) == 5:  # the second pass's second layer
            raise MemoryError("the card has no memory of its own left for another job")
        job = job_of(room, first, last, *rest)
        forget = job.forget

        def forgotten():
            gone.append(first)
            forget()

        job.forget = forgotten
        return job

    lender.job = watched
    passed(whole, own, 1, 4, [tokens(60, 11), tokens(80, 12)])
    assert made == [1, 2, 3, 1, 2] and gone == [1, 2, 3, 1]


def test_what_cannot_be_lent_is_refused(cores):
    own, opened, arrays = cores
    with pytest.raises(ValueError, match="no such layers to lend"):
        card_lent.Lent(own, opened(), 2, 2, LEAST, card_lent.Copies())
    with pytest.raises(ValueError, match="at least one"):
        card_lent.Lent(own, opened(), 1, 2, 0, card_lent.Copies())
