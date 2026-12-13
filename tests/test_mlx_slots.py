"""Slots of one device computing at the same time, on the MLX engine with real models.

Skipped unless MLX is installed and the models are already on this machine.

Unlike sharing a pass, computing beside another slot must change nothing:
every comparison here is for exactly the same tokens, and where scores are
compared, exactly the same bytes.
"""

import threading

import pytest

pytest.importorskip("mlx_lm")

from fjotur.agent import DeviceAgent  # noqa: E402
from fjotur.contract import ChunkRef, Part, Slot  # noqa: E402
from fjotur.coordinate import generate  # noqa: E402
from fjotur.engines.mlx import MlxEngine  # noqa: E402

SMALL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
LARGE = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
WHOLE, OTHER = ChunkRef(SMALL), ChunkRef(LARGE)
FRONT = ChunkRef(SMALL, Part(0, 12, reads_tokens=True, gives_scores=False))
BACK = ChunkRef(SMALL, Part(12, None, reads_tokens=False, gives_scores=True))
N = 40


@pytest.fixture(scope="module")
def prompts():
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer

    made = {}
    for repo in (SMALL, LARGE):
        if not isinstance(try_to_load_from_cache(repo, "config.json"), str):
            pytest.skip(f"{repo} is not on this machine")
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        made[repo] = []
        for question in ("Explain in two sentences why the sky is blue.", "List three uses of a binary heap."):
            ids = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True)
            made[repo].append(list(ids if isinstance(ids, list) else ids["input_ids"]))
    return made


@pytest.fixture()
def device():
    engine = MlxEngine(gather_seconds=5.0)
    agent = DeviceAgent("mini", engine, 8 * 2**30)
    yield agent, engine
    agent.assign([])
    engine.close()


def at_once(*works):
    """Run each on a thread of its own, started together; their results in order."""
    results, gate = [None] * len(works), threading.Barrier(len(works))

    def run(i):
        gate.wait(60)
        results[i] = works[i]()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(works))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(180)
    assert not any(thread.is_alive() for thread in threads)
    return results


def test_two_models_in_two_slots_write_at_the_same_time_what_each_writes_alone(device, prompts):
    agent, engine = device
    agent.assign([Slot("small", 1, None, frozenset({WHOLE})), Slot("large", 1, None, frozenset({OTHER}))])
    alone = [list(agent.generate("a", WHOLE, "a", prompts[SMALL][0], N)),
             list(agent.generate("b", OTHER, "b", prompts[LARGE][0], N))]
    assert engine.most_at_once == 1
    for round_ in range(3):
        together = at_once(
            lambda: list(agent.generate("c", WHOLE, f"c{round_}", prompts[SMALL][0], N)),
            lambda: list(agent.generate("d", OTHER, f"d{round_}", prompts[LARGE][0], N)),
        )
        assert together == alone
    assert engine.most_at_once == 2  # they really overlapped


def test_a_model_cut_over_two_slots_of_one_device_gives_the_very_same_scores(device, prompts):
    agent, engine = device
    prompt = prompts[SMALL][0]

    def scores(table):
        agent.assign(table)
        out = []
        for i, tokens in enumerate([prompt, [7], [8], [9]]):
            hidden = agent.run(f"f{i}", FRONT, "job", tokens=tokens).hidden
            out.append(agent.run(f"b{i}", BACK, "job", hidden=hidden, with_scores=True).scores.data)
        agent.drop("job")
        return out

    one_slot = scores([Slot("0", 2, None, frozenset({FRONT, BACK}))])
    two_slots = scores([Slot("front", 2, None, frozenset({FRONT})), Slot("back", 2, None, frozenset({BACK}))])
    assert one_slot == two_slots
    # And with another job running through the same two slots at the same moment.
    line = [(agent, FRONT), (agent, BACK)]
    alone = list(generate(line, "x", prompt, 20))
    agent.drop("x")
    both = at_once(lambda: list(generate(line, "y", prompt, 20)), lambda: list(generate(line, "z", prompts[SMALL][1], 20)))
    assert both[0] == alone


def test_a_slot_that_batches_keeps_its_batches_full_while_another_slot_writes(device, prompts):
    agent, engine = device
    agent.assign([Slot("together", 2, None, frozenset({WHOLE}), batch=True), Slot("large", 1, None, frozenset({OTHER}))])
    alone = list(agent.generate("l", OTHER, "alone", prompts[LARGE][0], N))
    engine.pass_sizes.clear()
    ready = threading.Barrier(2)

    def batched(i):
        def work():
            written = []
            for token in agent.generate(f"s{i}", WHOLE, f"s{i}", prompts[SMALL][i], N):
                written.append(token)
                if len(written) == 1:
                    ready.wait(60)
            return written
        return work

    results = at_once(batched(0), batched(1), lambda: list(agent.generate("m", OTHER, "beside", prompts[LARGE][0], N)))
    assert results[2] == alone
    assert len(results[0]) == len(results[1]) == N and engine.pass_sizes[2] >= N - 3
    assert engine.most_at_once == 2


def test_a_chunk_moved_to_another_slot_takes_what_it_remembers_along(device, prompts):
    agent, engine = device
    prompt = prompts[SMALL][0]
    agent.assign([Slot("a", 2, None, frozenset({WHOLE}), batch=True)])
    whole = list(agent.generate("w", WHOLE, "whole", prompt, 30))
    agent.drop("whole")
    # Alone in a batching slot a job is computed exactly as anywhere else.
    first = list(agent.generate("p", WHOLE, "moved", prompt, 12))
    other = list(agent.generate("q", WHOLE, "also", prompts[SMALL][1], 5))
    agent.assign([Slot("b", 2, None, frozenset({WHOLE}))])  # same chunk, another slot: another thread from here on
    rest = list(agent.generate("r", WHOLE, "moved", [first[-1]], 18))
    assert first + rest == whole
    assert engine.tokens_read(WHOLE, "also") == len(prompts[SMALL][1]) + len(other) - 1
    assert set(engine._lanes) <= {"", "b"}  # the lane of the slot that is gone was closed


def test_a_slot_can_be_taken_away_while_another_keeps_writing(device, prompts):
    agent, engine = device
    agent.assign([Slot("small", 1, None, frozenset({WHOLE})), Slot("large", 1, None, frozenset({OTHER}))])
    alone = list(agent.generate("a", WHOLE, "alone", prompts[SMALL][0], N))
    list(agent.generate("b", OTHER, "warm", prompts[LARGE][0], 3))
    stream, written = agent.generate("c", WHOLE, "busy", prompts[SMALL][0], N), []
    for token in stream:
        written.append(token)
        if len(written) == 10:
            agent.assign([Slot("small", 1, None, frozenset({WHOLE}))])  # the large model leaves memory
    assert written == alone and OTHER not in agent.live()["loaded"]


def test_a_chunk_can_change_slot_while_jobs_are_writing_on_it(device, prompts):
    """The move waits for the pass in hand; passes already queued follow the
    chunk to its new thread. Nothing hangs and nothing changes."""
    agent, engine = device
    prompt = prompts[SMALL][0]
    agent.assign([Slot("a", 4, None, frozenset({WHOLE}))])
    alone = list(agent.generate("w", WHOLE, "alone", prompt, 60))
    agent.drop("alone")
    for batch in (False, True):
        agent.assign([Slot("a", 4, None, frozenset({WHOLE}), batch=batch)])
        moved = threading.Event()

        def write(job):
            written = []
            for token in agent.generate(f"w-{job}", WHOLE, job, prompt, 60):
                written.append(token)
                if len(written) == 20 and not moved.is_set():
                    moved.set()
                    for i in range(6):  # back and forth while tokens keep coming
                        agent.assign([Slot("ab"[i % 2 == 0], 4, None, frozenset({WHOLE}), batch=batch)])
            return written

        if batch:  # two jobs sharing passes: the same length, and each still where its reader left it
            results = at_once(lambda: write("x1"), lambda: write("x2"))
            assert [len(r) for r in results] == [60, 60]
            assert engine.tokens_read(WHOLE, "x1") == engine.tokens_read(WHOLE, "x2") == len(prompt) + 59
            agent.drop("x1")
            agent.drop("x2")
        else:
            assert at_once(lambda: write("y"))[0] == alone
            agent.drop("y")


def test_a_repeated_pass_is_refused_even_while_the_first_one_is_still_waiting_its_turn(device, prompts):
    from fjotur.agent import AgentError

    agent, engine = device
    agent.assign([Slot("0", 4, None, frozenset({WHOLE}))])
    position = agent.run("first", WHOLE, "job", tokens=prompts[SMALL][0]).read
    long_prompt = (prompts[SMALL][1] * 60)[:3000]
    busy = threading.Thread(target=lambda: agent.run("long", WHOLE, "other", tokens=long_prompt))
    busy.start()
    while not any(w["chunk_id"] == "long" for w in agent.live()["running"]):
        pass
    results = {}

    def send(chunk_id):
        try:
            results[chunk_id] = agent.run(chunk_id, WHOLE, "job", tokens=[7], at=position).read
        except AgentError as error:
            results[chunk_id] = error

    original = threading.Thread(target=send, args=("original",))
    original.start()
    while not any(w["chunk_id"] == "original" for w in agent.live()["running"]):
        pass
    send("again")  # the same pass, sent a second time under another name
    original.join(60)
    busy.join(60)
    assert results["original"] == position + 1
    assert isinstance(results["again"], AgentError) and "out of step" in str(results["again"])
    assert engine.tokens_read(WHOLE, "job") == position + 1


def test_a_slot_that_comes_and_goes_leaves_no_thread_behind(device, prompts):
    agent, engine = device
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    for i in range(3):
        agent.assign([*agent.table, Slot(f"probe-{i}", 1, None, frozenset({FRONT}))])
        agent.run(f"p{i}", FRONT, "probe", tokens=[1, 2, 3])
        agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    assert set(engine._lanes) <= {"0"}


def test_a_prompt_read_on_one_device_and_answered_on_another_is_the_very_same_answer(prompts):
    from fjotur.coordinate import read_elsewhere

    engines = [MlxEngine(), MlxEngine()]
    reader, writer = (DeviceAgent(name, engine, 8 * 2**30) for name, engine in zip("rw", engines))
    try:
        for agent in (reader, writer):
            agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
        prompt = prompts[SMALL][0]
        alone = list(writer.generate("a", WHOLE, "alone", prompt, N))
        assert list(read_elsewhere((reader, WHOLE), (writer, WHOLE), "moved", prompt, N)) == alone
        assert reader.live()["job_memory_bytes"].get(WHOLE, {}) == {}
    finally:
        for agent, engine in zip((reader, writer), engines):
            agent.assign([])
            engine.close()


def test_one_model_in_two_slots_writes_two_jobs_side_by_side_exactly_as_alone(device, prompts):
    agent, engine = device
    agent.assign([Slot("a", 1, None, frozenset({WHOLE})), Slot("b", 1, None, frozenset({WHOLE}))])
    assert engine.used_bytes() == engine.bytes_together([WHOLE])  # in memory once
    alone = [list(agent.generate("x", WHOLE, f"alone{i}", prompts[SMALL][i], N)) for i in range(2)]
    assert engine.most_at_once == 1
    for round_ in range(3):
        together = at_once(*(
            (lambda i=i: list(agent.generate(f"w{i}", WHOLE, f"r{round_}-{i}", prompts[SMALL][i], N))) for i in range(2)
        ))
        assert together == alone
    assert engine.most_at_once == 2


def test_a_job_that_finds_its_slot_taken_goes_on_in_another_slot_of_the_same_model(device, prompts):
    agent, engine = device
    agent.assign([Slot("a", 1, None, frozenset({WHOLE})), Slot("b", 1, None, frozenset({WHOLE}))])
    prompt = prompts[SMALL][0]
    whole = list(agent.generate("w", WHOLE, "whole", prompt, 30))
    agent.drop("whole")
    first = list(agent.generate("p", WHOLE, "moved", prompt, 12))  # in slot a
    blocker = agent.generate("q", WHOLE, "blocker", prompts[SMALL][1], 5)  # takes slot a
    next(blocker)
    rest = list(agent.generate("r", WHOLE, "moved", [first[-1]], 18))  # so this goes on in b, on another thread
    blocker.close()
    assert first + rest == whole


def test_two_jobs_keep_writing_while_their_model_goes_between_one_slot_and_two(device, prompts):
    agent, engine = device
    one = [Slot("one", 2, None, frozenset({WHOLE}))]
    two = [Slot("a", 1, None, frozenset({WHOLE})), Slot("b", 1, None, frozenset({WHOLE}))]
    agent.assign(one)
    alone = [list(agent.generate("x", WHOLE, f"alone{i}", prompts[SMALL][i], 60)) for i in range(2)]
    switched = threading.Event()

    def write(i):
        written = []
        for token in agent.generate(f"w{i}", WHOLE, f"job{i}", prompts[SMALL][i], 60):
            written.append(token)
            if i == 0 and len(written) == 15 and not switched.is_set():
                switched.set()
                for n in range(6):
                    agent.assign(two if n % 2 == 0 else one)
        return written

    assert at_once(lambda: write(0), lambda: write(1)) == alone


@pytest.mark.parametrize("sampling", [None, "sampled"])
def test_a_job_taken_over_as_state_after_the_helper_wrote_part_of_it_ends_as_if_one_device_wrote_it(prompts, sampling):
    """What taking over by state rests on, as far as one machine can show: two
    engines, the state already holding tokens the helper wrote, with and
    without sampling."""
    from fjotur.contract import Sampling

    how = Sampling(temperature=0.8, seed=7) if sampling else Sampling()
    engines = [MlxEngine(), MlxEngine()]
    helper, main = (DeviceAgent(name, engine, 8 * 2**30) for name, engine in zip(("helper", "main"), engines))
    try:
        for agent in (helper, main):
            agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
        prompt = prompts[SMALL][0]
        whole = list(main.generate("a", WHOLE, "alone", prompt, N, how))
        main.drop("alone")
        for written_by_helper in (1, 9, 25):
            job = f"job{written_by_helper}"
            first = list(helper.generate("h", WHOLE, f"{job}/helper", prompt, written_by_helper, how))
            helper.give_state(WHOLE, f"{job}/helper", (main, WHOLE), as_job=job)
            rest = list(main.generate("m", WHOLE, job, [first[-1]], N - written_by_helper, how))
            assert first + rest == whole
    finally:
        for agent, engine in zip((helper, main), engines):
            agent.assign([])
            engine.close()
