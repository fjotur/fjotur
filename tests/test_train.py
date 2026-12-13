"""The unit of training: an update computed on a chunk at a version, applied
by the copy that may write, followed by the others."""

import pytest
from fake_engine import FakeEngine

from fjotur.agent import AgentError, DeviceAgent
from fjotur.contract import ChunkRef, Part, Slot
from fjotur.coordinate import check_helper, generate
from fjotur.engine import EngineError
from fjotur.train import ahead, loss_of, step

WHOLE = ChunkRef("m")
FRONT, BACK = ChunkRef("m", Part(0, 2, True, False)), ChunkRef("m", Part(2, None, False, True))
DATA = [([5, 6, 7], [10.0, 10.0, 10.0]), ([8, 9], [14.0, 14.0])]  # what is read, and what should follow each position


def device(name, writable=False, engine=None):
    agent = DeviceAgent(name, engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 2, None, frozenset({WHOLE}), writable=frozenset({WHOLE} if writable else ()))])
    return agent


def test_computing_an_update_changes_nothing_and_is_settled_like_other_work():
    agent = device("w", writable=True)
    before = loss_of((agent, WHOLE), DATA)
    update = agent.train_step("c1", WHOLE, "t", DATA)
    assert update.of(WHOLE) and update.positions == 5 and update.loss == pytest.approx(before)
    assert loss_of((agent, WHOLE), DATA) == before and agent.table[0].chunks == {WHOLE}
    assert not agent.live()["job_memory_bytes"].get(WHOLE) and not agent.live()["running"]
    assert [(r.kind, r.outcome, r.tokens) for r in agent.settled] == [
        ("evaluate", "done", 5), ("train_step", "done", 5), ("evaluate", "done", 5)]


def test_a_step_moves_every_copy_to_the_same_new_version_and_lowers_the_loss():
    writer, helper = device("w", writable=True), device("h")
    before = loss_of((writer, WHOLE), DATA)
    taken = step((writer, WHOLE), [(helper, WHOLE)], {"w": DATA[:1], "h": DATA[1:]}, rate=0.25)
    assert taken.version != "base" and taken.positions == 5 and taken.loss == pytest.approx(before)
    assert not taken.without and not taken.left_behind
    (w, new), (h, same) = taken.copies
    assert new == same == ChunkRef("m", version=taken.version) and w.table[0].chunks == h.table[0].chunks == {new}
    assert w.table[0].writable == {new} and h.table[0].writable == frozenset()
    assert loss_of((w, new), DATA) == loss_of((h, new), DATA) < before
    # The step both took is the step one device takes on all the data.
    alone = device("a", writable=True)
    assert loss_of(step((alone, WHOLE), [], {"a": DATA}, rate=0.25).copies[0], DATA) == pytest.approx(loss_of((w, new), DATA))
    assert list(generate([(w, new)], "j", [1, 2], 3))  # the new version takes work


def test_only_the_writable_copy_decides_and_a_follower_takes_exactly_what_it_took():
    writer, helper = device("w", writable=True), device("h")
    update = writer.train_step("c1", WHOLE, "t", DATA)
    with pytest.raises(AgentError, match="not the writable one"):
        helper.apply_update(WHOLE, [update], 0.25)
    new = writer.apply_update(WHOLE, [update], 0.25)
    with pytest.raises(EngineError, match="not to"):
        helper.apply_update(WHOLE, [update], 0.5, expect=new.version)  # another rate is another version
    assert helper.table[0].chunks == {WHOLE}  # and nothing was changed by trying
    assert helper.apply_update(WHOLE, [update], 0.25, expect=new.version) == new
    with pytest.raises(EngineError, match="it was computed on"):
        writer.apply_update(new, [update], 0.25)  # the update was computed on the version before


def test_a_copy_that_did_not_follow_is_another_model_and_is_not_used_for_the_others():
    class Deaf(FakeEngine):
        def apply(self, *args, **kwargs):
            raise EngineError("cannot be reached")

    writer, helper = device("w", writable=True), device("h", engine=Deaf())
    taken = step((writer, WHOLE), [(helper, WHOLE)], {"w": DATA}, rate=0.25)
    assert list(taken.left_behind) == ["h"] and len(taken.copies) == 1
    with pytest.raises(ValueError, match="not the same model"):
        check_helper([taken.copies[0]], [(helper, WHOLE)])
    with pytest.raises(ValueError, match="same version"):
        step(taken.copies[0], [(helper, WHOLE)], {"w": DATA}, rate=0.25)


def test_a_helper_whose_update_does_not_arrive_does_not_hold_the_step_up():
    class Broken(FakeEngine):
        def train_step(self, ref, examples):
            raise EngineError("out of memory")

    writer, helper = device("w", writable=True), device("h", engine=Broken())
    taken = step((writer, WHOLE), [(helper, WHOLE)], {"w": DATA[:1], "h": DATA[1:]}, rate=0.25)
    assert list(taken.without) == ["h"] and taken.positions == 3
    assert [agent.name for agent, _ in taken.copies] == ["w", "h"]  # it still followed
    broken_writer = device("x", writable=True, engine=Broken())
    with pytest.raises(EngineError):
        step((broken_writer, WHOLE), [], {"x": DATA}, rate=0.25)


def test_a_chunk_that_remembers_a_job_is_not_given_new_weights_under_it():
    writer = device("w", writable=True)
    update = writer.train_step("c1", WHOLE, "t", DATA)
    list(generate([(writer, WHOLE)], "talk", [1, 2, 3], 2))
    with pytest.raises(AgentError, match="remembers jobs"):
        writer.apply_update(WHOLE, [update], 0.25)
    writer.drop("talk")
    assert writer.apply_update(WHOLE, [update], 0.25).version != "base"


def test_a_trained_version_cannot_be_loaded_from_the_files():
    fresh = DeviceAgent("f", FakeEngine(), 1000)
    with pytest.raises(AgentError, match="is not held here"):
        fresh.assign([Slot("0", 1, None, frozenset({ChunkRef("m", version="t-0123")}))])


def test_the_front_of_a_model_is_read_elsewhere_and_only_the_back_is_trained():
    reader, trainer = DeviceAgent("r", FakeEngine(), 1000), DeviceAgent("t", FakeEngine(), 1000)
    reader.assign([Slot("0", 1, None, frozenset({FRONT}))])
    trainer.assign([Slot("0", 1, None, frozenset({BACK}), writable=frozenset({BACK}))])
    made = ahead([(reader, FRONT)], [(tokens, targets) for tokens, targets in DATA])
    assert [hidden.shape for hidden, _ in made] == [(3,), (2,)] and not reader.live()["job_memory_bytes"].get(FRONT)
    taken = step((trainer, BACK), [], {"t": made}, rate=0.25)
    assert taken.copies[0][1] == ChunkRef("m", BACK.part, version=taken.version)


def test_an_engine_that_does_not_train_says_so():
    class Plain:
        pass

    agent = DeviceAgent("p", FakeEngine(), 1000)
    agent._engine = type("NoTraining", (), {name: getattr(FakeEngine, name) for name in dir(FakeEngine)
                                            if not name.startswith("__") and name not in ("train_step", "apply")})()
    agent._engine.__dict__.update(FakeEngine().__dict__)
    with pytest.raises(AgentError, match="does not train"):
        agent.train_step("c", WHOLE, "t", DATA)
