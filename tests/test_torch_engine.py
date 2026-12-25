"""The PyTorch engine against an implementation it shares no code with, and
what it refuses.

The engine tests in ``test_engine_contract.py`` only show that the engine
agrees with itself: a wrong convention for positions would pass all of them.
Here its scores are compared with those of the transformers library on the
same weights in 32 bits: for a whole prompt, for tokens read one at a time
after it, for several read in one pass, and after some are taken back. Skipped unless torch and transformers are installed and the model
is already on this machine.
"""

import dataclasses
import math

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from fjotur.contract import Array, ChunkRef, Part  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.torch import TorchEngine  # noqa: E402

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
FOUR_BITS = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
WHOLE = ChunkRef(REPO)


def on_this_machine(repo):
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(repo, "config.json"), str):
        pytest.skip(f"{repo} is not on this machine")


def scores(out):
    return np.frombuffer(out.scores.data, dtype="float32").reshape(out.scores.shape)


def test_scores_are_those_of_an_independent_implementation(record_property):
    transformers = pytest.importorskip("transformers")
    on_this_machine(REPO)
    tok = transformers.AutoTokenizer.from_pretrained(REPO, local_files_only=True)
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain in two sentences why the sky is blue."}], add_generation_prompt=True
    )
    ids = list(ids if isinstance(ids, list) else ids["input_ids"])
    reference = transformers.AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32, local_files_only=True).eval()

    def expected(sequence):
        with torch.no_grad():
            return reference(torch.tensor([sequence])).logits[0].numpy()

    engine = TorchEngine("cpu", "float32")
    engine.load(WHOLE)
    out = engine.run(WHOLE, "job", tokens=ids, last=len(ids), with_scores=True)
    whole_prompt = float(np.abs(scores(out) - expected(ids)).max())
    sequence, feed, one_at_a_time = list(ids), [out.tokens[-1]], 0.0
    for _ in range(8):  # positions after the first pass: where a wrong position would show
        sequence += feed
        want = expected(sequence)[-1]
        out = engine.run(WHOLE, "job", tokens=feed, with_scores=True)
        one_at_a_time = max(one_at_a_time, float(np.abs(scores(out)[-1] - want).max()))
        assert out.tokens[0] == int(want.argmax())
        feed = [out.tokens[0]]
    # What checking guesses does: several tokens in one pass after earlier ones,
    # then some of them taken back and others read in their place.
    guesses = [10, 11, 22, 33]
    out = engine.run(WHOLE, "job", tokens=guesses, last=4, with_scores=True)
    several = float(np.abs(scores(out) - expected(sequence + guesses)[-4:]).max())
    out = engine.run(WHOLE, "job", tokens=[44, 55], rewind=2, last=2, with_scores=True)
    after_rewind = float(np.abs(scores(out) - expected(sequence + guesses[:2] + [44, 55])[-2:]).max())
    engine.close()
    record_property("score gap to the reference, several tokens after earlier ones", several)
    record_property("score gap to the reference, after taking tokens back", after_rewind)
    assert several < 1e-3 and after_rewind < 1e-3
    record_property("score gap to the reference, whole prompt", whole_prompt)
    record_property("score gap to the reference, one token at a time", one_at_a_time)
    assert whole_prompt < 1e-3 and one_at_a_time < 1e-3  # scores span about 50


def test_weights_it_cannot_compute_are_refused():
    on_this_machine(REPO)
    engine = TorchEngine("cpu", "float32")
    with pytest.raises(EngineError, match="unquantized"):
        engine.load(ChunkRef(REPO, quantization="4bit"))
    with pytest.raises(EngineError, match="computes in float32"):
        engine.bytes_together([ChunkRef(REPO, compute_dtype="float16")])
    assert engine.used_bytes() == 0
    engine.close()


def test_a_quantized_copy_is_refused_when_opened():
    on_this_machine(FOUR_BITS)
    engine = TorchEngine("cpu", "float32")
    with pytest.raises(EngineError, match="not an unquantized model"):
        engine.load(ChunkRef(FOUR_BITS))
    engine.close()


def test_an_array_in_another_number_type_is_refused():
    on_this_machine(REPO)
    engine = TorchEngine("cpu", "float32")
    back = ChunkRef(REPO, Part(23, None, reads_tokens=False, gives_scores=True))
    engine.load(back)
    half = Array((1, 1, 896), "float16", bytes(896 * 2))
    with pytest.raises(EngineError, match="float16"):
        engine.run(back, "job", hidden=half)
    engine.close()


def test_sizes_are_in_the_number_type_held_in_memory():
    on_this_machine(REPO)
    wide, narrow = TorchEngine("cpu", "float32"), TorchEngine("cpu", "bfloat16")
    assert wide.bytes_together([WHOLE]) == 2 * narrow.bytes_together([WHOLE])
    assert wide.used_bytes() == 0  # asking loaded nothing
    wide.close()
    narrow.close()


def graphics():
    """The graphics device torch can compute on here, if any."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else None


@pytest.mark.parametrize("where", ["cpu", "graphics"])
def test_a_token_the_model_has_not_and_a_count_that_is_no_count_are_refused_before_the_job_is_touched(where):
    on_this_machine(REPO)
    device = graphics() if where == "graphics" else "cpu"
    if device is None:
        pytest.skip("no graphics device torch computes on here")
    engine = TorchEngine(device, "float32" if device == "cpu" else "bfloat16")
    engine.load(WHOLE)
    tokens = int(engine._chunks[WHOLE].source.held["table"]["table"].shape[0])
    prompt = [785, 6722, 315, 9625, 374]
    try:
        for job in ("asked", "never asked"):
            engine.run(WHOLE, job, tokens=prompt)
        for token in (tokens, tokens + 1, 10**6, 2**31, 2**40, -1, -tokens - 1, True, 1.0, "3", None):
            with pytest.raises(EngineError, match="not a token of this model"):
                engine.run(WHOLE, "asked", tokens=[token])  # one position: the step a card plays back
            with pytest.raises(EngineError, match="not a token of this model"):
                engine.run(WHOLE, "asked", tokens=[9, token])  # several
            with pytest.raises(EngineError, match="not a token of this model"):
                engine.run(WHOLE, "asked", tokens=[token], rewind=len(prompt))  # (nothing is taken back for a pass that is refused)
            with pytest.raises(EngineError, match="not a token of this model"):
                list(engine.generate(WHOLE, "writes", [3, token], 2))
        for count in (-1, -len(prompt), -(2**40), True, 1.0, "1", None):
            with pytest.raises(EngineError, match="that is not a number of tokens"):
                engine.rewind(WHOLE, "asked", count)
            with pytest.raises(EngineError, match="that is not a number of tokens"):
                engine.run(WHOLE, "asked", tokens=[9], rewind=count)
        for last in (0, 3, -1, 1.5, True, "1", None, 2**40):
            with pytest.raises(EngineError, match="asked for the last"):
                engine.run(WHOLE, "asked", tokens=[9, 9], rewind=2, last=last, with_scores=True)  # (nor for one asked about positions it has not)
        front, back = (dataclasses.replace(WHOLE, part=part) for part in (Part(0, 3, True, False), Part(3, None, False, True)))
        engine.load(front), engine.load(back)
        stream = engine.run(front, "fed", tokens=prompt).hidden
        engine.run(back, "fed", hidden=stream)
        one, positions, wide = stream.shape
        each = len(stream.data) // (positions * wide)
        for shape in ((2, positions, wide), (1, positions, wide * 2), (1, positions, wide + 1), (positions * wide,), (1, 1, positions, wide), (0,)):
            with pytest.raises(EngineError, match="where this chunk reads"):
                engine.run(back, "fed", hidden=Array(shape, stream.dtype, bytes(math.prod(shape) * each)), rewind=1)
        with pytest.raises(EngineError, match="where this chunk reads"):
            engine.run(back, "fed", hidden=Array(stream.shape, "int16" if each == 2 else "int32", stream.data), rewind=1)
        assert engine.tokens_read(back, "fed") == len(prompt)
        for chunk, nothing in ((front, {"tokens": []}), (back, {"hidden": Array((1, 0, wide), stream.dtype, b"")}), (WHOLE, {"tokens": []})):
            with pytest.raises(EngineError, match="a pass needs at least one position"):  # (and nothing is taken back for it)
                engine.run(chunk, "asked" if chunk is WHOLE else "fed", rewind=1, **nothing)
        assert (engine.tokens_read(front, "fed"), engine.tokens_read(back, "fed"), engine.tokens_read(WHOLE, "asked")) == (len(prompt),) * 3
        state = engine.export_state(WHOLE, "asked")
        for read in (-1, True, 1.0, None):
            with pytest.raises(EngineError, match="that is not a number of tokens"):
                engine.import_state(WHOLE, "wrong", dataclasses.replace(state, tokens_read=read))
        # It stands as it stood: what it reads next is what a job that was never asked reads.
        assert engine.tokens_read(WHOLE, "asked") == len(prompt)
        assert np.array_equal(scores(engine.run(WHOLE, "asked", tokens=[9], with_scores=True)), scores(engine.run(WHOLE, "never asked", tokens=[9], with_scores=True)))
    finally:
        engine.close()


def test_a_loss_is_taken_on_tokens_the_model_has_and_no_others():
    on_this_machine(REPO)
    engine = TorchEngine("cpu", "float32")
    engine.load(WHOLE)
    tokens = int(engine._chunks[WHOLE].source.held["table"]["table"].shape[0])
    try:
        assert engine.evaluate(WHOLE, [([785, 6722, 315], [6722, 315, 9625])])[1] == 3
        for token in (tokens, 10**6, -1, True, 1.0):
            with pytest.raises(EngineError, match="not a token of this model"):
                engine.evaluate(WHOLE, [([785, token, 315], [6722, 315, 9625])])
            with pytest.raises(EngineError, match="not a token of this model"):
                engine.evaluate(WHOLE, [([785, 6722, 315], [6722, token, 9625])])
    finally:
        engine.close()
