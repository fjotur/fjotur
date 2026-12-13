"""Reading an answer again on another device, and what is made of where the two differ."""

from dataclasses import replace

from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Sampling, Slot
from fjotur.coordinate import generate
from fjotur.verify import SEVERAL, SHARE, TIE, judge, recheck

WHOLE, PROMPT = ChunkRef("m"), [5, 6, 7]


class Wrong(FakeEngine):
    """A device that does not compute what the others do."""

    def run(self, ref, job, **kwargs):
        out = super().run(ref, job, **kwargs)
        return replace(out, tokens=tuple(token + 1 for token in out.tokens))


def device(engine):
    agent = DeviceAgent("d", engine, 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    return agent


def test_what_is_made_of_the_places_where_two_devices_differ():
    greedy, sampled = Sampling(), Sampling(1.0, seed=3)
    assert judge(100, [], [], greedy) == "agree"
    assert judge(100, range(SEVERAL + 2), [], sampled) == "disagree" and SEVERAL + 2 >= SHARE * 100  # many: another model
    assert judge(1000, [4, 9], [], sampled) == "undecided"  # a few draws at the meeting of two tokens look like a changed token
    assert judge(1000, [4, 9], [0.0, TIE / 2], greedy) == "agree"  # ties, taken one way by one and the other way by the other
    assert judge(1000, [4, 9], [0.0, 4 * TIE], greedy) == "disagree"  # the best was not taken
    assert judge(10, [1, 2], [], sampled) == "undecided"  # a short answer: too few positions to go by their share


def test_a_device_that_computes_the_same_agrees_and_one_that_does_not_is_seen_and_nothing_is_left():
    writer, right, wrong = device(FakeEngine()), device(FakeEngine()), device(Wrong())
    for sampling in (Sampling(), Sampling(0.8, seed=5)):
        written = list(generate([(writer, WHOLE)], "job", PROMPT, 12, sampling))
        writer.drop("job")
        same = recheck([(right, WHOLE)], "check", PROMPT, written, sampling)
        assert same.verdict == "agree" and same.positions == 12 and str(same) == "agree: all 12 positions"
        other = recheck([(wrong, WHOLE)], "check", PROMPT, written, sampling)
        assert other.verdict == "disagree" and len(other.differ) == 12 and "12 of 12 positions differ" in str(other)
        tampered = [*written[:5], written[5] + 1, *written[6:]]
        assert recheck([(right, WHOLE)], "check", PROMPT, tampered, Sampling(0.8, seed=5)).differ[0] == 5
    for agent in (right, wrong):
        assert not any(agent.live()["job_memory_bytes"].values()) and not agent.live()["running"]
    assert recheck([(right, WHOLE)], "check", PROMPT, []).verdict == "agree"


def test_a_long_answer_is_checked_a_piece_at_a_time_and_comes_out_the_same(monkeypatch):
    from fjotur import verify

    writer, right = device(FakeEngine()), device(FakeEngine())
    sampling = Sampling(0.8, seed=5)
    written = list(generate([(writer, WHOLE)], "job", PROMPT, 23, sampling))
    tampered = [*written[:17], written[17] + 1, *written[18:]]
    whole = [recheck([(right, WHOLE)], "check", PROMPT, text, sampling) for text in (written, tampered)]
    monkeypatch.setattr(verify, "PIECE", 5)  # five pieces, the last one short
    assert [recheck([(right, WHOLE)], "check", PROMPT, text, sampling) for text in (written, tampered)] == whole
    assert whole[0].verdict == "agree" and whole[1].differ[0] == 17
