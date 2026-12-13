"""Jobs sharing passes on the MLX engine, on a real model.

Skipped unless MLX is installed and the model is already on this machine.

Sharing a pass changes a job's scores slightly, so a shared job is not
compared token for token with the job alone: where two tokens are nearly
tied, either may win. What is checked is that every token a shared job wrote
scores, in the same job computed alone, within ``NEAR`` of the best one.
"""

import threading

import pytest

pytest.importorskip("mlx_lm")

import numpy as np  # noqa: E402

from fjotur.agent import DeviceAgent  # noqa: E402
from fjotur.contract import ChunkRef, Sampling, Slot  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.mlx import MlxEngine  # noqa: E402

REPO = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
WHOLE = ChunkRef(REPO)
NEAR = 0.3  # measured gaps between shared and alone are 0.06 to 0.16
QUESTIONS = [
    "Explain in two sentences why the sky is blue.",
    "Hi",
    "用一句話說明什麼是雜湊表,並舉一個生活中的例子。",
    "List three uses of a binary heap, briefly, and say which one matters most to you.",
]


@pytest.fixture(scope="module")
def prompts():
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer

    if not isinstance(try_to_load_from_cache(REPO, "config.json"), str):
        pytest.skip(f"{REPO} is not on this machine")
    tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    made = []
    for question in QUESTIONS:
        ids = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True)
        made.append(list(ids if isinstance(ids, list) else ids["input_ids"]))
    assert len({len(p) for p in made}) == len(made), "the prompts are meant to differ in length"
    return made


@pytest.fixture()
def device(prompts):
    # A long wait for the jobs of the previous pass: these tests check which
    # jobs end up in a pass, and must not depend on how fast threads wake.
    engine = MlxEngine(gather_seconds=5.0)
    agent = DeviceAgent("mini", engine, 4 * 2**30)
    agent.assign([Slot("together", 8, None, frozenset({WHOLE}), batch=True)])
    yield agent, engine
    agent.assign([])
    engine.close()


def write_together(agent, jobs, count, sampling=Sampling(), after=None):
    """Each job writes ``count[job]`` tokens on a thread of its own. All take
    their first token (the prompt is read alone) before any goes on, so from
    then on they ask together. ``after(job, n)`` runs once a job has n tokens."""
    written, errors, ready = {job: [] for job in jobs}, {}, threading.Barrier(len(jobs))

    def work(job):
        stream = agent.generate(f"w-{job}", WHOLE, job, jobs[job], count[job], sampling)
        try:
            for token in stream:
                written[job].append(token)
                if len(written[job]) == 1:
                    ready.wait(60)
                if after is not None:
                    after(job, len(written[job]))
        except threading.BrokenBarrierError:
            pass  # another job failed before this one went on
        except Exception as error:
            errors[job] = error
            ready.abort()
        finally:
            stream.close()

    threads = [threading.Thread(target=work, args=(job,)) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert not any(thread.is_alive() for thread in threads), "a job never finished"
    return written, errors


def shortfall_alone(engine, prompt, written, sampling=Sampling()):
    """For each written token, how far its score is below the best one when
    the job is computed alone, token by token."""
    job, short, feed = "alone", [], prompt
    for token in written:
        scores = engine.run(WHOLE, job, tokens=feed, with_scores=True, sampling=sampling).scores
        scores = np.frombuffer(scores.data, dtype=scores.dtype).reshape(scores.shape)[-1]
        short.append(float(scores.max() - scores[token]))
        feed = [token]
    engine.drop(WHOLE, job)
    return short


def test_jobs_of_different_lengths_share_passes_and_write_what_they_would_alone(device, prompts):
    agent, engine = device
    jobs = {f"j{i}": prompt for i, prompt in enumerate(prompts)}
    written, errors = write_together(agent, jobs, dict.fromkeys(jobs, 30))
    assert not errors
    for job, prompt in jobs.items():
        assert len(written[job]) == 30
        assert max(shortfall_alone(engine, prompt, written[job])) <= NEAR
        assert engine.tokens_read(WHOLE, job) == len(prompt) + 29  # the last token written is not read back
    # 29 tokens each after the first: nearly every pass must have served all four.
    assert engine.pass_sizes[4] >= 27
    assert sum(engine.pass_sizes.values()) <= 32


def test_a_shared_job_with_nobody_to_share_with_writes_exactly_what_an_unshared_one_does(device, prompts):
    agent, engine = device
    shared = list(agent.generate("a", WHOLE, "shared", prompts[0], 20))
    alone = list(engine.generate(WHOLE, "unshared", prompts[0], 20))
    assert shared == alone
    assert set(engine.pass_sizes) == {1}


def test_jobs_leave_one_by_one_and_the_rest_go_on(device, prompts):
    agent, engine = device
    jobs = {f"j{i}": prompt for i, prompt in enumerate(prompts)}
    count = {"j0": 8, "j1": 16, "j2": 24, "j3": 32}
    written, errors = write_together(agent, jobs, count)
    assert not errors
    for job, prompt in jobs.items():
        assert len(written[job]) == count[job]
        assert max(shortfall_alone(engine, prompt, written[job])) <= NEAR
    assert all(engine.pass_sizes[size] >= 6 for size in (4, 3, 2))


def test_a_job_that_arrives_late_joins_a_batch_already_well_into_writing(device, prompts):
    agent, engine = device
    jobs = {"early0": prompts[0], "early1": prompts[3]}
    late, done = [], threading.Event()

    def latecomer():
        late.extend(agent.generate("w-late", WHOLE, "late", prompts[2], 25))
        done.set()

    def after(job, n):
        if job == "early0" and n == 15:
            threading.Thread(target=latecomer).start()

    written, errors = write_together(agent, jobs, dict.fromkeys(jobs, 45), after=after)
    assert not errors and done.wait(60) and len(late) == 25
    for job, prompt in jobs.items():
        assert max(shortfall_alone(engine, prompt, written[job])) <= NEAR
    assert max(shortfall_alone(engine, prompts[2], late)) <= NEAR
    assert engine.pass_sizes[3] >= 20  # the three really wrote together


def test_a_job_that_shared_passes_continues_alone_and_moves_like_any_other(device, prompts):
    agent, engine = device
    jobs = {"a": prompts[0], "b": prompts[1]}
    written, errors = write_together(agent, jobs, dict.fromkeys(jobs, 12))
    assert not errors
    # What it remembers holds exactly the tokens it read, in every layer.
    state = agent.export_state(WHOLE, "a")
    assert state.tokens_read == len(prompts[0]) + 11
    assert {layer.keys.shape[2] for layer in state.layers.values()} == {state.tokens_read}
    # A copy made from that state gives the same scores as the job itself.
    agent.import_state(WHOLE, "copy", state)
    last = [written["a"][-1]]
    own = agent.run("x", WHOLE, "a", tokens=last, with_scores=True)
    copy = agent.run("y", WHOLE, "copy", tokens=last, with_scores=True)
    assert own.tokens == copy.tokens and own.scores.data == copy.scores.data
    # And going on alone still writes what the job would write alone.
    more = list(agent.generate("z", WHOLE, "b", [written["b"][-1]], 10))
    assert max(shortfall_alone(engine, prompts[1], written["b"] + more)) <= NEAR
    # Taking back tokens works on a job that was in a batch.
    agent.rewind(WHOLE, "a", 5)
    assert engine.tokens_read(WHOLE, "a") == state.tokens_read + 1 - 5


def test_stopping_one_job_mid_batch_leaves_the_others_writing(device, prompts):
    agent, engine = device
    jobs = {f"j{i}": prompt for i, prompt in enumerate(prompts[:3])}
    sizes = []

    def after(job, n):
        if job == "j0" and n == 6:
            sizes.append(agent.live()["job_memory_bytes"][WHOLE])  # looking does not break the batch up
        if job == "j1" and n == 10:
            agent.drop("j1", stop=True)

    written, errors = write_together(agent, jobs, dict.fromkeys(jobs, 25), after=after)
    assert not errors
    assert agent.idle("j1", timeout=10)
    assert len(written["j1"]) < 25 and len(written["j0"]) == len(written["j2"]) == 25
    assert engine.tokens_read(WHOLE, "j1") == 0  # forgotten
    assert all(size > 0 for size in sizes[0].values())
    for job in ("j0", "j2"):
        assert max(shortfall_alone(engine, jobs[job], written[job])) <= NEAR
    assert engine.pass_sizes[3] >= 5 and engine.pass_sizes[2] >= 10


def test_a_job_the_chunk_forgot_fails_alone_and_a_failed_pass_fails_every_job_in_it(device, prompts, monkeypatch):
    agent, engine = device
    jobs = {"a": prompts[0], "b": prompts[1]}

    def forget(job, n):
        if job == "a" and n == 5:
            engine.drop(WHOLE, "a")  # behind the agent's back

    written, errors = write_together(agent, jobs, dict.fromkeys(jobs, 12), after=forget)
    assert set(errors) == {"a"} and isinstance(errors["a"], EngineError)
    assert len(written["b"]) == 12

    def broken(ref, wants):
        raise EngineError("the pass broke")

    def break_it(job, n):
        if job == "c" and n == 4:
            monkeypatch.setattr(engine, "_write_together", broken)

    jobs = {"c": prompts[0], "d": prompts[1]}
    written, errors = write_together(agent, jobs, dict.fromkeys(jobs, 12), after=break_it)
    assert set(errors) == {"c", "d"} and all(isinstance(error, EngineError) for error in errors.values())
    assert agent.live()["running"] == []  # the seats came back


def test_with_sampling_each_job_draws_by_its_own_seed_and_position(device, prompts):
    import mlx.core as mx

    from fjotur.engines.mlx import _key

    agent, engine = device
    sampling = Sampling(temperature=0.8, seed=11)
    jobs = {f"j{i}": prompt for i, prompt in enumerate(prompts)}
    written, errors = write_together(agent, jobs, dict.fromkeys(jobs, 20), sampling=sampling)
    assert not errors
    same = total = 0
    for job, prompt in jobs.items():
        feed = prompt
        for position, token in enumerate(written[job], start=len(prompt) - 1):
            scores = engine.run(WHOLE, "alone", tokens=feed, with_scores=True).scores
            scores = np.frombuffer(scores.data, dtype=scores.dtype).reshape(scores.shape)[-1]
            drawn = engine._on_worker(
                lambda: int(mx.random.categorical(mx.array(scores) / 0.8, key=_key(11, position)).item())
            )
            same, total, feed = same + (drawn == token), total + 1, [token]
        engine.drop(WHOLE, "alone")
    # The draw is the same function of seed and position as alone; only a
    # near tie in the perturbed scores can turn out differently.
    assert same >= 0.9 * total


def test_a_job_stopped_while_sharing_passes_is_left_whole_and_carries_on(device, prompts):
    agent, engine = device
    jobs, seen = {"stopped": prompts[0], "other": prompts[3]}, []

    def after(job, n):
        if job == "stopped" and n == 3:
            agent.stop("stopped", WHOLE)
        if job == "other" and n == 6:  # asked while the other job is still writing in the same slot
            seen.append((agent.idle("stopped", WHOLE, 30), agent.tokens_read(WHOLE, "stopped")))

    written, errors = write_together(agent, jobs, {"stopped": 12, "other": 12}, after=after)
    assert not errors and len(written["stopped"]) == 3 and len(written["other"]) == 12
    # Three tokens written: the prompt and two of them were read, and nothing after the stop.
    assert seen == [(True, len(prompts[0]) + 2)] and agent.tokens_read(WHOLE, "stopped") == len(prompts[0]) + 2
    more = list(agent.generate("more", WHOLE, "stopped", written["stopped"][2:], 4))
    assert max(shortfall_alone(engine, prompts[0], written["stopped"] + more)) < NEAR


def test_an_engine_kept_from_idling_writes_the_same_and_stops_its_thread_when_closed(prompts):
    import time

    plain, warm = MlxEngine(), MlxEngine(stay_warm=0.5)
    try:
        written = {}
        for name, engine in (("plain", plain), ("warm", warm)):
            agent = DeviceAgent(name, engine, 4 * 2**30)
            agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
            written[name] = list(agent.generate("g", WHOLE, "job", prompts[0], 8))
            time.sleep(0.05)  # idle for a moment, the chip kept busy in one of them
            written[name] += list(agent.generate("h", WHOLE, "job", written[name][-1:], 4))
            agent.assign([])
        assert written["plain"] == written["warm"]
        assert any(thread.name == "mlx-warm" for thread in threading.enumerate())
    finally:
        plain.close()
        warm.close()
    deadline = time.monotonic() + 2
    while any(thread.name == "mlx-warm" for thread in threading.enumerate()) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not any(thread.name == "mlx-warm" for thread in threading.enumerate())
