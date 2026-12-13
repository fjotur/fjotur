"""The MLX engine on real models, carrying out work across two devices.

What every engine must do on one device is in ``test_engine_contract.py``.

Skipped unless MLX is installed and the model is already on this machine:
nothing is downloaded. Run with ``uv run --group mlx pytest tests/test_mlx_engine.py``.

Where a cut is expected to change nothing, the comparison is with the same
computation done without the cut, fed in the same pieces, and the gap in
scores must be exactly zero.
"""

import pytest

pytest.importorskip("mlx_lm")

import numpy as np  # noqa: E402

from fjotur.agent import DeviceAgent  # noqa: E402
from dataclasses import replace  # noqa: E402

from fjotur.contract import ChunkRef, Part, Sampling, Slot  # noqa: E402
from fjotur.engines.mlx import MlxEngine  # noqa: E402

REPO = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
CUT = 12
WHOLE = ChunkRef(REPO)
FRONT = ChunkRef(REPO, Part(0, CUT, reads_tokens=True, gives_scores=False))
BACK = ChunkRef(REPO, Part(CUT, None, reads_tokens=False, gives_scores=True))
GIB = 2**30


@pytest.fixture(scope="module")
def prompt():
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer

    if not isinstance(try_to_load_from_cache(REPO, "config.json"), str):
        pytest.skip(f"{REPO} is not on this machine")
    tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain in two sentences why the sky is blue."}], add_generation_prompt=True
    )
    return list(ids if isinstance(ids, list) else ids["input_ids"])


# -- carrying out work across two devices (two engines in this process)

LARGE = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


@pytest.fixture(scope="module")
def two_devices(prompt):
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(LARGE, "config.json"), str):
        pytest.skip(f"{LARGE} is not on this machine")
    cuts = {}
    for at in (14, 18):
        cuts[at] = (
            ChunkRef(LARGE, Part(0, at, reads_tokens=True, gives_scores=False)),
            ChunkRef(LARGE, Part(at, None, reads_tokens=False, gives_scores=True)),
        )
    engines = [MlxEngine(), MlxEngine(), MlxEngine()]
    y, x, z = (DeviceAgent(n, e, 8 * GIB) for n, e in zip("yxz", engines))
    y.assign([Slot("0", 8, None, frozenset({cuts[14][0], cuts[18][0]}))])
    x.assign([Slot("a", 8, None, frozenset({cuts[14][1], cuts[18][1]})), Slot("b", 8, None, frozenset({WHOLE}))])
    z.assign([Slot("0", 8, None, frozenset({ChunkRef(LARGE)}))])
    lines = {at: [(y, front), (x, back)] for at, (front, back) in cuts.items()}
    yield lines, (x, WHOLE), [(z, ChunkRef(LARGE))], engines
    for agent in (y, x, z):
        agent.assign([])
    for engine in engines:
        engine.close()


def test_a_line_over_two_devices_writes_what_one_device_writes(two_devices, prompt):
    from fjotur.coordinate import generate

    lines, _, alone, _ = two_devices
    assert list(generate(lines[14], "line", prompt, 24)) == list(generate(alone, "line-alone", prompt, 24))


def test_the_cut_moves_while_a_job_is_running(two_devices, prompt):
    """Start with the cut after layer 14, move it to after layer 18 part way
    through. Layers 14 to 17 and what they remember about the job change
    device; the text comes out the same as on one device."""
    from fjotur.coordinate import generate, move_cut

    lines, _, alone, engines = two_devices
    stream = generate(lines[14], "moving", prompt, 12)
    before = [next(stream) for _ in range(12)]
    move_cut("moving", lines[14], lines[18])
    after = list(generate(lines[18], "moving", [before[-1]], 12))
    assert before + after == list(generate(alone, "moving-alone", prompt, 24))
    # Both layouts are loaded on each device, yet each device holds its layers once.
    assert engines[0].used_bytes() < engines[2].used_bytes() and engines[1].used_bytes() < 2 * engines[2].used_bytes()


def test_guess_and_check_over_two_devices_matches_the_same_passes_on_one(two_devices, prompt):
    """The small model on device X guesses for the large model laid out over
    Y and X. The same procedure on one device must give the same tokens,
    kept or replaced at the same places."""
    from fjotur.coordinate import guess_and_check

    lines, guesser, alone, _ = two_devices
    over_two = list(guess_and_check(lines[14], guesser, "gc-two", prompt, 40, guesses_per_round=4))
    on_one = list(guess_and_check(alone, guesser, "gc-one", prompt, 40, guesses_per_round=4))
    assert over_two == on_one
    kept = sum(1 for _, was_guess in over_two if was_guess)
    assert 0 < kept < 40  # some guesses kept, some replaced


def test_two_jobs_at_once_through_a_shared_chunk_do_not_disturb_each_other(two_devices, prompt):
    """Two threads drive two jobs through the same two devices at the same
    time. Each must write exactly what it writes when it runs alone."""
    import threading

    from fjotur.coordinate import generate

    lines, *_ = two_devices
    prompts = {"both-a": prompt, "both-b": prompt[:-3] + [2610, 525] + prompt[-3:]}
    alone = {job: list(generate(lines[14], f"{job}-alone", tokens, 20)) for job, tokens in prompts.items()}
    together, gate = {}, threading.Barrier(2)

    def work(job):
        gate.wait()
        together[job] = list(generate(lines[14], job, prompts[job], 20))

    threads = [threading.Thread(target=work, args=(job,)) for job in prompts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert together == alone and alone["both-a"] != alone["both-b"]


def test_the_cut_moves_on_devices_with_no_room_to_spare(prompt):
    """Each device has memory for its largest layout and nothing more. Both
    layouts are listed in the table while the job moves, which only fits
    because they share layers."""
    from huggingface_hub import try_to_load_from_cache

    from fjotur.coordinate import generate, move_cut

    if not isinstance(try_to_load_from_cache(LARGE, "config.json"), str):
        pytest.skip(f"{LARGE} is not on this machine")
    front14, back14 = ChunkRef(LARGE, Part(0, 14, True, False)), ChunkRef(LARGE, Part(14, None, False, True))
    front18, back18 = ChunkRef(LARGE, Part(0, 18, True, False)), ChunkRef(LARGE, Part(18, None, False, True))
    engines = [MlxEngine(), MlxEngine(), MlxEngine()]
    y = DeviceAgent("y", engines[0], engines[0].bytes_together([front18]) + 1)
    x = DeviceAgent("x", engines[1], engines[1].bytes_together([back14]) + 1)
    z = DeviceAgent("z", engines[2], 8 * GIB)

    def rows(*refs):
        return [Slot("0", 4, None, frozenset(refs))]

    y.assign(rows(front14))
    x.assign(rows(back14))
    z.assign(rows(ChunkRef(LARGE)))
    old, new = [(y, front14), (x, back14)], [(y, front18), (x, back18)]
    stream = generate(old, "tight", prompt, 10)
    before = [next(stream) for _ in range(10)]
    held_by_x = engines[1].used_bytes()

    y.assign(rows(front14, front18))
    x.assign(rows(back14, back18))
    assert not y.live()["waiting_for_memory"] and not x.live()["waiting_for_memory"]
    move_cut("tight", old, new)
    y.assign(rows(front18))
    x.assign(rows(back18))

    assert engines[1].used_bytes() == engines[1].bytes_together([back18]) < held_by_x  # X gave four layers back
    assert y.live()["free_memory_bytes"] >= 0
    after = list(generate(new, "tight", [before[-1]], 10))
    assert before + after == list(generate([(z, ChunkRef(LARGE))], "tight-alone", prompt, 20))
    for agent, engine in zip((y, x, z), engines):
        agent.assign([])
        engine.close()
