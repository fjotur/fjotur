"""Noticing that a main line has become slower than it was, and which device made it so."""

import pytest

from fjotur.capability import Capabilities, Source, Timing
from fjotur.contract import ChunkRef
from fjotur.contract import Settlement
from fjotur.pace import LineWatch, Slowdowns, busy_otherwise, scaled
from fjotur.place import Concurrency, ModelFacts


def write(watch, job, start, end, ms, alone=True):
    """The line writes ``job`` alone from ``start`` to ``end`` (seconds), a token every ``ms``."""
    when = start
    while when < end:
        watch.token(job, when, alone)
        when += ms / 1000


def test_a_line_of_one_device_that_writes_slower_in_two_stretches_in_a_row_names_that_device():
    watch = LineWatch(10.0, ["a"], {"a": 9.0})
    write(watch, "j1", 0, 60, 10)  # how it was: the reference
    write(watch, "j2", 60, 180, 25)  # two and a half times slower, two stretches
    assert watch.verdict(119) is None  # the first slow stretch has not even ended
    found = watch.verdict(180)
    assert found.device == "a" and found.factor == pytest.approx(2.5, rel=0.05) and found.reference_ms == pytest.approx(10, rel=0.05)
    assert watch.verdict(181) is None  # said once


def test_one_slow_stretch_is_not_enough():
    watch = LineWatch(10.0, ["a"], {})
    write(watch, "j1", 0, 60, 10)
    write(watch, "j2", 60, 120, 30)
    write(watch, "j3", 120, 240, 10)
    assert watch.verdict(240) is None


def test_a_stretch_with_too_few_tokens_says_nothing_either_way_and_a_slow_one_long_before_does_not_count():
    watch = LineWatch(10.0, ["a"], {})
    write(watch, "j1", 0, 60, 10)
    write(watch, "j2", 60, 120, 30)
    write(watch, "j3", 130, 130.05, 10)  # a few tokens in the stretch between: no evidence
    write(watch, "j4", 180, 240, 30)
    assert watch.verdict(240).device == "a"
    late = LineWatch(10.0, ["a"], {})
    write(late, "j1", 0, 60, 10)
    write(late, "j2", 60, 120, 30)
    write(late, "j4", 600, 660, 30)  # the slow stretch before is too long ago to be taken with this one
    assert late.verdict(660) is None


def test_a_burst_in_one_corner_of_a_stretch_is_one_stall_not_a_stretch():
    watch = LineWatch(10.0, ["a"], {})
    write(watch, "j1", 0, 60, 10)
    write(watch, "j2", 60, 61, 30)  # 33 slow intervals, all within one second
    write(watch, "j3", 120, 121, 30)
    assert watch.verdict(200) is None


def test_tokens_written_beside_another_job_are_not_counted():
    watch = LineWatch(10.0, ["a"], {})
    write(watch, "j1", 0, 60, 10)
    write(watch, "j2", 60, 180, 30, alone=False)  # slower because two jobs share the line: by design
    assert watch.verdict(180) is None
    assert "j2" not in watch.alone_jobs and "j1" in watch.alone_jobs


def test_a_line_slower_than_predicted_from_the_start_is_not_taken_for_normal():
    watch = LineWatch(10.0, ["a"], {})
    write(watch, "j1", 0, 120, 20)
    found = watch.verdict(120)
    assert found.device == "a" and found.reference_ms == 10.0 and found.factor == pytest.approx(2, rel=0.05)


def test_a_line_faster_than_predicted_is_watched_against_what_it_does():
    watch = LineWatch(10.0, ["a"], {})  # predicted with a round trip a streamed token does not carry
    write(watch, "j1", 0, 60, 6)
    write(watch, "j2", 60, 180, 9.5)  # under the prediction, but half as fast again as it was
    assert watch.verdict(180).factor == pytest.approx(9.5 / 6, rel=0.05)


def test_a_pause_in_a_stretch_does_not_make_it_slow():
    watch = LineWatch(10.0, ["a"], {})
    write(watch, "j1", 0, 60, 10)
    for start in (60, 120):
        write(watch, f"j{start}", start, start + 30, 10)
        watch.token(f"j{start}", start + 50, True)  # 20 s without a token: carried to another line, say
    assert watch.verdict(180) is None


def test_on_a_cut_line_the_device_whose_own_time_grew_is_named():
    watch = LineWatch(10.0, ["a", "b"], {"a": 4.0, "b": 4.0})
    write(watch, "j1", 0, 60, 10)
    watch.passes("a", "j1", [4.0] * 5999)
    watch.passes("b", "j1", [4.0] * 5999)
    write(watch, "j2", 60, 180, 18)
    watch.passes("a", "j2", [4.1] * 3000)
    watch.passes("b", "j2", [12.0] * 3000)
    found = watch.verdict(180)
    assert found.device == "b" and found.factor == pytest.approx(3, rel=0.05) and found.line_factor == pytest.approx(1.8, rel=0.05)


def test_a_cut_line_slower_while_every_device_computes_as_before_names_none_and_is_not_said_again():
    watch = LineWatch(10.0, ["a", "b"], {"a": 4.0, "b": 4.0})
    write(watch, "j1", 0, 60, 10)
    write(watch, "j2", 60, 300, 20)
    for job in ("j1", "j2"):
        for device in "ab":
            watch.passes(device, job, [4.0] * 12000)
    found = watch.verdict(180)
    assert found.device is None and found.line_factor == pytest.approx(2, rel=0.05)
    assert watch.verdict(300) is None  # it is how this line now is


def test_a_slow_device_is_counted_slower_for_a_while_and_longer_each_time_it_is_slow_again_soon_after():
    slow = Slowdowns(forgive_after_s=600, longest_s=2400, relapse_s=3600)
    first = slow.slowed("a", 2.0, 0)
    assert first.until == 600 and slow.factors(599) == {"a": 2.0} and slow.factors(600) == {}
    again = slow.slowed("a", 1.8, 1000)  # 400 s after it was forgiven
    assert again.relapses == 1 and again.until == 1000 + 1200
    assert slow.slowed("a", 1.9, 1100).relapses == 1  # still counted slower: found so again, no relapse
    assert slow.slowed("a", 1.9, 1100).until == 1100 + 1200
    assert slow.slowed("a", 2.0, 2300 + 3600 + 1).relapses == 0  # long after it was forgiven: as the first time
    assert slow.slowed("b", 3.0, 0).until == 600


def test_counting_a_device_slower_changes_a_copy_of_what_it_computes_and_nothing_else():
    cap, model = Capabilities(), ModelFacts("m", 4, 10, 10, 1, True, 8, 4)
    cap.put_timing("a", model, Timing(2.0, 5.0, 1.0), Source("then"))
    cap.put_timing("b", model, Timing(2.0, 5.0, 1.0), Source("then"))
    cap.put_curve(Concurrency(True, {1: 10.0, 2: 12.0}, "a", ChunkRef("m")), Source("then"))
    out = scaled(cap, {"a": 3.0})
    (timing, _), = [out.timings[key] for key in out.timings if key[0] == "a"]
    assert (timing.ms_per_layer, timing.ms_per_pass, timing.ms_to_score) == (6.0, 5.0, 3.0)  # not the round trip in a pass
    assert out.curves[("a", ChunkRef("m"), True)][0].ms_per_token == {1: 30.0, 2: 36.0}
    assert [out.timings[key][0] for key in out.timings if key[0] == "b"] == [Timing(2.0, 5.0, 1.0)]
    assert [cap.timings[key][0] for key in cap.timings if key[0] == "a"] == [Timing(2.0, 5.0, 1.0)]
    assert scaled(cap, {}) is cap


def test_a_pass_is_put_in_the_stretch_its_token_was_handed_out_in_whenever_it_is_read():
    watch = LineWatch(10.0, ["a", "b"], {"a": 4.0, "b": 4.0})
    write(watch, "j1", 0, 120, 10)  # 12000 tokens: the first from its prompt, then a pass each
    watch.passes("b", "j1", [4.0] * 2000)  # read late, and a few at a time
    watch.passes("b", "j1", [None] * 3999)  # passes that did not end well take their place and nothing else
    watch.passes("b", "j1", [9.0] * 6000)
    watch.passes("b", "nobody", [99.0])  # not a job that had the line alone: not taken in
    watch.verdict(121)
    # Where a token fell is reckoned in floating point here: one or two at the edge may land on the other side.
    assert watch.reference.passes["b"] == pytest.approx(4.0, abs=0.01)
    assert watch._counted[-1].passes["b"] == pytest.approx(9.0, abs=0.01)


def test_what_else_a_device_was_busy_with_is_its_share_of_the_window_ending_with_the_lines_last_work():
    def did(job, start, end):
        return Settlement(f"{job}#", job, "run", start, end, "done", 1)

    records = [did("line", 0, 50), did("line", 60, 100), did("other", 70, 80), did("other", 75, 90), did("other", 95, 130),
               did("other", 0, 30)]  # the last before the window: not counted
    assert busy_otherwise(records, {"line"}, 60) == pytest.approx((90 - 70 + 100 - 95) / 60)
    assert busy_otherwise(records, {"nobody"}, 60) == 0.0  # nothing of the line's: no window to speak of
    assert busy_otherwise([did("line", 0, 10)], {"line"}, 60) == 0.0


def write_at(watch, job, start, end, ms, position):
    """As ``write``, the job's tokens written from ``position`` of its text on."""
    when = start
    while when < end:
        watch.token(job, when, True, position)
        when, position = when + ms / 1000, position + 1


def test_a_device_whose_prediction_was_off_from_the_start_is_not_blamed_for_another_that_slowed():
    # The line was slower than predicted from the start, a's timings having said it was faster than it is; then b slows.
    watch = LineWatch(10.0, ["a", "b"], {"a": 2.0, "b": 4.0})
    write(watch, "j1", 0, 60, 14)
    watch.passes("a", "j1", [6.0] * 4285)
    watch.passes("b", "j1", [4.0] * 4285)
    write(watch, "j2", 60, 180, 16)
    watch.passes("a", "j2", [6.0] * 7500)
    watch.passes("b", "j2", [6.5] * 7500)
    found = watch.verdict(180)
    assert found.device == "b" and found.factor == pytest.approx(1.625, rel=0.05)


def test_a_long_text_is_compared_only_with_tokens_written_as_far_into_their_texts():
    watch = LineWatch(10.0, ["a"], {})
    write_at(watch, "short", 0, 60, 10, 20)
    write_at(watch, "long", 60, 180, 25, 5000)  # every token looks back over 5000 positions: slower, and as it should be
    assert watch.verdict(180) is None
    write_at(watch, "longer still", 180, 300, 25, 5000)
    assert watch.verdict(300) is None
    write_at(watch, "long and slow", 300, 420, 50, 5000)
    found = watch.verdict(420)
    assert found.device == "a" and found.factor == pytest.approx(2, rel=0.05) and found.reference_ms == pytest.approx(25, rel=0.05)
    from fjotur.pace import band_of

    assert [band_of(p) for p in (0, 1023, 1024, 2047, 2048, 5000, 8191, 8192)] == [0, 0, 1, 1, 2, 3, 3, 4]
