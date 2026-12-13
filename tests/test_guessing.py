"""Guesses of a job's next tokens from its own text: what is guessed, how many, and when it is not worth a longer pass.
And the guesses a model's own layer gives with each pass: how many are asked, and which are read."""
import pytest

from fjotur.engines.guessing import Costs, FromItsLayer, FromTheText


def timed(costs, positions, seconds):
    """Passes of that length have taken this long, often enough to be believed."""
    for _ in range(Costs.FIRST):
        costs.took(positions, seconds)


def cheap():
    costs = Costs()
    for positions in range(1, 18):
        timed(costs, positions, 1.0 + 0.05 * (positions - 1))
    return costs


def test_what_followed_the_last_tokens_where_they_last_stood_is_the_guess():
    looking = FromTheText().of([1, 2, 3, 4, 5, 9, 1, 2, 3, 7, 8, 6, 2, 3], cheap())
    assert looking.guess(8) == [7, 8]  # after "2 3" the latest time: 7 8 (two at first); the earlier 4 5 is not it
    looking.add([7])
    assert looking.guess(8) == [8, 6]  # the longer run "2 3 7" is looked up before the run of two
    assert FromTheText().of([1, 2, 3, 4], cheap()).guess(8) == []  # nothing stood here before
    assert FromTheText().of([5, 5, 5], cheap()).guess(8) == [5]  # what followed "5 5" was the last 5, and the text ends there
    assert looking.guess(1) == [8] and looking.guess(0) == []  # no more than there is room for


def test_a_run_shorter_than_the_least_is_not_looked_up():
    assert FromTheText(least=2).of([1, 2, 9, 9, 2], cheap()).guess(8) == []
    assert FromTheText(least=1, longest=1).of([1, 2, 9, 9, 2], cheap()).guess(8) == [9, 9]
    with pytest.raises(ValueError):
        FromTheText(least=3, longest=2)


def test_how_many_are_guessed_is_earned():
    text = list(range(100, 140))
    free = Costs()  # a device where positions more cost nothing: only what was earned limits the guesses
    for positions in range(1, 18):
        timed(free, positions, 1.0)
    looking = FromTheText(most=16).of([*text, *text[:2]], free)
    sizes = []
    for _ in range(4):  # every guess holds: twice as many each time, to the most
        guessed = looking.guess(99)
        sizes.append(len(guessed))
        looking.held(len(guessed), len(guessed))
        looking.add(guessed)
    assert sizes == [2, 4, 8, 16]
    guessed = looking.guess(99)
    looking.held(len(guessed), 2)  # two of them held: three next time
    looking.add(guessed)
    assert len(looking.guess(99)) == 3
    looking.held(3, 0)
    assert len(looking.guess(99)) == 1


def test_no_more_is_guessed_than_the_longer_pass_is_worth_on_the_device():
    text = list(range(100, 140))
    dear = Costs()  # a device where a pass of any more positions than one takes twice as long
    for positions in range(1, 18):
        timed(dear, positions, 1.0 if positions == 1 else 2.0)
    looking = FromTheText().of([*text, *text[:2]], dear)
    assert looking.guess(99) == []  # one or two guesses that hold half the time do not bring a second token's worth
    for _ in range(12):
        looking.held(2, 2)  # its guesses have been holding
    assert len(looking.guess(99)) > 2  # now several are expected to hold, which is worth a pass twice as long
    unknown = FromTheText().of([*text, *text[:2]], Costs())
    assert len(unknown.guess(99)) == 2  # nothing timed yet: tried
    costs = Costs()
    costs.took(1, 1.0)
    costs.took(3, 40.0)  # the first pass of a length is not believed: it is often slow for reasons that do not come again
    assert costs.against_one(3) == pytest.approx(1.2)
    costs.took(3, 4.0)
    costs.took(3, 4.0)
    assert costs.against_one(3) == 4.0 and costs.against_one(5) > 4.0 and costs.against_one(2) == pytest.approx(1.1)
    costs.took(3, 40.0)  # nor does one pass that waited for something else move it
    assert costs.against_one(3) == 4.0
    for _ in range(9):  # what it has been doing lately is what counts
        costs.took(3, 2.0)
    assert costs.against_one(3) == 2.0


def test_what_is_looked_up_is_offered_with_what_it_is_expected_to_bring():
    looking = FromTheText().of([1, 2, 3, 4, 5, 9, 1, 2, 3], cheap())
    found, brings = looking.offer(8)
    # two guesses that each hold half the time, in a pass of three positions: 1 + 1/2 + 1/4 tokens for 1.1 passes of one
    assert found == [4, 5] == looking.guess(8) and brings == pytest.approx(1.75 / 1.1)
    assert looking.offer(0) == ([], 1.0) and FromTheText().of([1, 2, 3, 4], cheap()).offer(8) == ([], 1.0)


def test_a_layers_guesses_are_read_after_the_text_they_were_guessed_after_and_asked_as_far_as_they_hold():
    costs = cheap()
    layer = FromItsLayer(costs, most=4)
    assert costs.a_draft() == Costs.UNKNOWN  # none timed yet: a tenth of a pass of one
    asked = layer.wanted(8)
    assert asked == 2  # held half the time: 1.5 tokens for 1.15 passes with one, 1.75 for 1.3 with two, 1.875 for 1.45 with three
    assert layer.offer(8, 20) == ([], 1.0)  # nothing given yet
    layer.given([7, 8, 9], 20)
    assert layer.offer(8, 21) == ([], 1.0) and layer.offer(8, 19) == ([], 1.0)  # the text stands elsewhere: not its guesses
    found, brings = layer.offer(8, 20)
    assert found == [7, 8, 9] and brings == pytest.approx(1.875 / 1.15)  # (what they cost is spent: the longer pass alone counts)
    assert layer.offer(2, 20)[0] == [7, 8] and layer.offer(0, 20) == ([], 1.0) and layer.wanted(0) == 0 and layer.wanted(-1) == 0
    layer.given([], None)
    assert layer.offer(8, 20) == ([], 1.0)
    for _ in range(12):
        layer.held(2, 2)  # the first two have been holding; nothing shows of a third
    assert layer.wanted(8) == 3 and layer.wanted(2) == 2  # (a third, which holds half the time for all that is known; no more than the pass after may read)
    for _ in range(12):
        layer.held(3, 1)  # the second does not hold any more: the third was never put to the test
    assert layer.wanted(8) == 1
    layer.given([7, 8, 9], 30)
    assert layer.offer(8, 30)[0] == [7]
    for _ in range(12):
        layer.held(1, 0)
    assert layer.wanted(8) == 0 and layer.offer(8, 30) == ([], 1.0)  # not worth a longer pass, nor what they cost
    with pytest.raises(ValueError):
        FromItsLayer(costs, most=0)


def test_what_a_layers_guess_costs_is_timed_and_counts_against_asking_for_it():
    costs = cheap()
    for _ in range(Costs.RECENT + 3):
        costs.drafted(2, 3.0)  # two guesses in three passes of one: each as dear as a pass and a half
    costs.drafted(0, 50.0)  # (a pass that gave none says nothing of what one costs)
    assert costs.a_draft() == pytest.approx(1.5)
    layer = FromItsLayer(costs)
    assert layer.wanted(8) == 0  # 1.5 tokens for 2.55 passes of one
    for _ in range(12):
        layer.held(4, 4)
    assert layer.wanted(8) == 0  # and however they hold: a token more for more than a pass more
    for _ in range(Costs.RECENT):
        costs.drafted(4, 0.4)
    assert costs.a_draft() == pytest.approx(0.1) and layer.wanted(8) >= 4  # what it has been costing lately is what counts
    layer.given([1, 2, 3, 4, 5, 6], 9)
    assert len(layer.offer(8, 9)[0]) == 6
    few = FromItsLayer(costs, most=4)
    for _ in range(12):
        few.held(4, 4)
    few.given([1, 2, 3, 4, 5, 6], 9)
    assert few.offer(8, 9)[0] == [1, 2, 3, 4] and few.wanted(8) == 4  # no more than ``most`` are read, nor asked
    slow = Costs()  # where a pass of one takes two seconds, a guess that takes one is half a pass
    slow.took(3, 2.0)
    assert not slow.knows_one()
    slow.took(1, 2.0)
    assert slow.knows_one()
    slow.drafted(3, 3.0)
    assert slow.a_draft() == pytest.approx(0.5)
    for _ in range(Costs.AGAIN - 1):
        slow.took(4, 5.0)
    assert slow.knows_one()
    slow.took(2, 3.0)  # so many longer passes since: it may not be what a pass of one takes any more
    assert not slow.knows_one()
    slow.took(1, 1.0)
    assert slow.knows_one() and slow.against_one(4) == pytest.approx(2.5)  # (each was held against the pass of one of its time, which took 2)


def test_how_often_a_layers_guesses_held_is_kept_for_the_next_text_of_the_model():
    costs, known = cheap(), []
    first = FromItsLayer(costs, most=4, known=known)
    assert known == [0.5] * 4
    for _ in range(12):
        first.held(2, 2)
    first.held(4, 1)  # the second did not hold: nothing is known of those after it, which were not put to the test
    assert known[0] > 0.9 and 0.6 < known[1] < 0.7 and known[2:] == [0.5, 0.5]
    first.held(2, 2)
    first.held(2, 2)
    again = FromItsLayer(costs, most=4, known=known)
    assert again.wanted(8) == first.wanted(8) == 3  # the next text asks at once what the last had found worth asking
    for _ in range(12):
        again.held(1, 0)
    assert again.wanted(8) == 0 and known[0] < 0.1
    after = FromItsLayer(costs, most=4, known=known)
    assert after.wanted(8) > 0  # but no text starts from worse than even: in this one they may hold
    assert FromItsLayer(costs, most=2, known=known).wanted(8) == 2 and len(known) == 4


def a_pass(layer, at, guesses=(7, 8, 9, 6)):
    """One pass as the engine has it: the layer is asked for as many guesses as wanted, and gives them."""
    asked = layer.wanted(8)
    layer.given(list(guesses[:asked]), at if asked else None)
    return asked


def test_a_layers_guess_no_longer_asked_is_tried_every_so_often_and_asked_again_once_it_holds():
    dear = Costs()  # a device where each position more takes half a pass of one: a guess must hold 6 times in 10 to be worth asking
    for positions in range(1, 18):
        timed(dear, positions, 1.0 + 0.5 * (positions - 1))
    layer = FromItsLayer(dear, most=4)
    soon, late = FromItsLayer.SOON, FromItsLayer.LATE
    assert [a_pass(layer, 30) for _ in range(soon)] == [0] * soon  # held half the time for all that is known: none asked
    assert a_pass(layer, 30) == 1  # so many passes without one: one is asked, to be tried
    assert layer.offer(8, 30) == ([7], FromItsLayer.TRIED)  # and read, for all it is expected to bring (a token and a half for a pass and a half)
    assert layer.offer(0, 30) == ([], 1.0)  # (not where the pass may read none)
    layer.offer(8, 30)
    layer.held(1, 0)  # it did not hold: the next is waited for twice as long
    assert [a_pass(layer, 31) for _ in range(2 * soon)] == [0] * (2 * soon) and a_pass(layer, 31) == 1
    layer.offer(8, 31)
    layer.held(1, 0)
    waits = []
    for _ in range(4):  # nor is one that was not read (the text's guesses were): twice as long each time, to the longest
        waits.append(0)
        while a_pass(layer, 32) == 0:
            waits[-1] += 1
    assert waits == [4 * soon, late, late, late]
    layer.offer(8, 32)
    layer.held(1, 1)  # one held: not yet often enough to be asked for what it brings, and tried again as soon as at first
    assert [a_pass(layer, 33) for _ in range(soon)] == [0] * soon and a_pass(layer, 33) == 1
    layer.offer(8, 33)
    layer.held(1, 1)  # and now it holds often enough: asked with every pass
    # The guess after those worth asking is tried likewise, by a wait of its own: the second, never put to the test yet.
    assert a_pass(layer, 35) == 2
    assert layer.offer(8, 35) == ([7, 8], FromItsLayer.TRIED)
    layer.held(2, 1)  # the first held, the one tried did not: it is waited for twice as long
    assert [a_pass(layer, 36) for _ in range(2 * soon)] == [1] * (2 * soon) and a_pass(layer, 36) == 2
    assert layer.offer(1, 36) == ([7], pytest.approx((1 + layer._holds[0]) / 1.5))  # (no room to read the one tried: what is worth reading, as ever)
    layer.offer(8, 36)
    layer.held(2, 2)  # it held: as soon as at first again
    assert [a_pass(layer, 37) for _ in range(soon)] == [1] * soon and a_pass(layer, 37) == 2
    # A pass that did not give the guess asked to be tried (the layer had lost the text, or was not sure) leaves it to the next.
    assert [a_pass(layer, 38) for _ in range(2 * soon)] == [1] * (2 * soon)
    assert layer.wanted(8) == 2
    layer.given([7], 38)
    assert layer.wanted(8) == 2 and layer.offer(8, 38) == ([7], pytest.approx((1 + layer._holds[0]) / 1.5))
    assert layer.wanted(1) == 1 and layer.wanted(0) == 0  # (no more than the pass after may read)
    # The first guess stops holding while the second has long been waited for in vain: the first is tried after its own wait.
    for _ in range(3):
        while a_pass(layer, 39) != 2:
            pass
    assert layer._wait[1] == late
    for _ in range(12):
        layer.offer(1, 39)
        layer.held(1, 0)
    assert [a_pass(layer, 40) for _ in range(soon)] == [0] * soon and a_pass(layer, 40) == 1


def test_a_pass_is_held_against_the_pass_of_one_position_of_its_time_and_what_was_timed_long_ago_is_forgotten():
    costs = Costs()
    costs.took(1, 1.0)
    timed(costs, 3, 2.0)
    assert costs.against_one(3) == 2.0
    costs.took(1, 4.0)  # the device has got busy: everything takes four times as long
    for _ in range(Costs.RECENT):
        costs.took(3, 8.0)
        costs.drafted(2, 4.0)
    assert costs.against_one(3) == 2.0 and costs.a_draft() == pytest.approx(0.5)  # and costs what it did, in passes of one
    costs.took(1, 1.0)  # idle again
    for _ in range(Costs.RECENT // 2):
        costs.took(3, 2.0)
    assert costs.against_one(3) == 2.0
    # a length found dear is not read again, so nothing would show that it is dear no longer: it is forgotten
    dear = Costs()
    dear.took(1, 1.0)
    timed(dear, 4, 9.0)
    dear.drafted(1, 5.0)
    assert dear.against_one(4) == 9.0 and dear.a_draft() == 5.0
    for _ in range(Costs.OLD):
        dear.took(1, 1.0)
    assert dear.against_one(4) == 9.0 and dear.a_draft() == 5.0
    dear.took(1, 1.0)
    assert dear.against_one(4) == pytest.approx(1.3) and dear.a_draft() == Costs.UNKNOWN  # as if never timed: tried again
    dear.took(4, 2.0)
    assert dear.against_one(4) == pytest.approx(1.3)  # (and believed after as many passes as at first)
    before = Costs()  # a pass timed before any of one position has nothing to be held against
    before.took(3, 2.0)
    before.drafted(1, 1.0)
    before.took(1, 1.0)
    assert before.against_one(3) == pytest.approx(1.2) and before.a_draft() == Costs.UNKNOWN
