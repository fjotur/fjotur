"""Training on the PyTorch engine, checked against the transformers library:
the update is the gradient that library's own model gives for the same loss,
and applying it leaves the scores that library gives after the same step.

Skipped unless torch and transformers are installed and the model is on this
machine. Everything runs on the processor in 32 bits.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import numpy as np  # noqa: E402

from fjotur.agent import AgentError, DeviceAgent  # noqa: E402
from fjotur.contract import ChunkRef, Part, Slot  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.torch import TorchEngine  # noqa: E402
from fjotur.train import ahead, loss_of, step  # noqa: E402

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
CUT = 22
FRONT = ChunkRef(REPO, Part(0, CUT, reads_tokens=True, gives_scores=False))
BACK = ChunkRef(REPO, Part(CUT, None, reads_tokens=False, gives_scores=True))
WHOLE = ChunkRef(REPO)
# Two short texts as token ids: what is read, and the token that should follow each position.
TEXTS = [[151644, 872, 198, 3838, 374, 264, 30863, 30, 151645, 198, 151644, 77091, 198, 32, 30863, 374],
         [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374, 19846, 13]]
EXAMPLES = [(text[:-1], text[1:]) for text in TEXTS]
RATE = 0.001  # plain steps on these two layers overshoot from about 0.01 on


@pytest.fixture(scope="module")
def here():
    """The model is on this machine: the engine would fetch one that is not, and no test downloads anything."""
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(REPO, "config.json"), str):
        pytest.skip(f"{REPO} is not on this machine")


@pytest.fixture(scope="module")
def library(here):
    model = transformers.AutoModelForCausalLM.from_pretrained(REPO, torch_dtype=torch.float32, local_files_only=True)
    model.eval()
    return model


def trained_names(name):
    """The library's name for a tensor of the back chunk, from the update's."""
    piece, _, short = name.partition(".")
    return "model.norm.weight" if piece == "scores" else f"model.layers.{piece}.{short}"


def library_gradients(model, examples):
    model.zero_grad()
    total, positions = 0.0, 0
    for tokens, targets in examples:
        logits = model(torch.tensor([tokens])).logits[0]
        total = total + torch.nn.functional.cross_entropy(logits, torch.tensor(targets), reduction="sum")
        positions += len(tokens)
    (total / positions).backward()
    return dict(model.named_parameters()), float((total / positions).detach())


@pytest.fixture()
def device(here):
    engine = TorchEngine("cpu", "float32")
    agent = DeviceAgent("t", engine, 8 * 2**30)
    agent.assign([Slot("0", 2, None, frozenset({FRONT, BACK, WHOLE}), writable=frozenset({BACK}))])
    yield agent
    agent.assign([])
    engine.close()


def as_numbers(array):
    return np.frombuffer(array.data, dtype=np.float32).reshape(array.shape)


def test_the_update_is_the_gradient_the_library_gives_and_computing_it_changes_nothing(library, device):
    features = ahead([(device, FRONT)], EXAMPLES)
    before = device.run("s0", WHOLE, "look", tokens=TEXTS[0], with_scores=True).scores
    device.drop("look")
    update = device.train_step("c", BACK, "t", features)
    theirs, loss = library_gradients(library, EXAMPLES)
    assert update.positions == sum(len(t) - 1 for t in TEXTS) and update.loss == pytest.approx(loss, rel=1e-4)
    assert set(update.arrays) == {f"{n}.{s}" for n in (22, 23) for s in (
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.q_proj.bias", "self_attn.k_proj.weight",
        "self_attn.k_proj.bias", "self_attn.v_proj.weight", "self_attn.v_proj.bias", "self_attn.o_proj.weight",
        "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    )} | {"scores.norm"}  # the token table is not in it
    for name, array in update.arrays.items():
        want = theirs[trained_names(name)].grad.numpy()
        assert np.abs(as_numbers(array) - want).max() <= 1e-4 * max(np.abs(want).max(), 1e-6) + 1e-7, name
    # Nothing moved: the same scores, the same version, no job left behind.
    after = device.run("s1", WHOLE, "look", tokens=TEXTS[0], with_scores=True).scores
    assert after.data == before.data and device.table[0].chunks == {FRONT, BACK, WHOLE}
    device.drop("look")
    assert not any(device.live()["job_memory_bytes"].values())


def test_applying_the_update_leaves_the_scores_the_library_has_after_the_same_step(library, device):
    import copy

    theirs = copy.deepcopy(library)
    features = ahead([(device, FRONT)], EXAMPLES)
    before = loss_of((device, BACK), features)
    taken = step((device, BACK), [], {"t": features}, rate=RATE)
    parameters, _ = library_gradients(theirs, EXAMPLES)
    with torch.no_grad():
        for name, parameter in parameters.items():
            if name.startswith(("model.layers.22.", "model.layers.23.", "model.norm.")):
                parameter -= RATE * parameter.grad
        want = theirs(torch.tensor([TEXTS[1]])).logits[0, -1].numpy()
    back = taken.copies[0][1]
    whole = ChunkRef(REPO, version=taken.version)
    assert back.version == taken.version != "base" and device.table[0].chunks == {
        ChunkRef(REPO, FRONT.part, version=taken.version), back, whole}  # every chunk of these weights moved together
    got = as_numbers(device.run("s", whole, "look", tokens=TEXTS[1], with_scores=True).scores)[-1]
    device.drop("look")
    base = library(torch.tensor([TEXTS[1]])).logits[0, -1].detach().numpy()
    moved = np.abs(want - base).max()
    assert moved > 0.05  # the step is large enough to see
    assert np.abs(got - want).max() < 0.01 * moved  # and the engine is where the library is after it
    again = ahead([(device, ChunkRef(REPO, FRONT.part, version=taken.version))], EXAMPLES)
    assert loss_of((device, back), again) < before


def test_what_the_files_do_not_hold_is_refused_not_made_up(device):
    other = DeviceAgent("o", TorchEngine("cpu", "float32"), 8 * 2**30)
    with pytest.raises((AgentError, EngineError), match="is not held here"):
        other.assign([Slot("0", 1, None, frozenset({ChunkRef(REPO, BACK.part, version="t-0000000000000000")}))])
    half = DeviceAgent("h", TorchEngine("cpu", "bfloat16"), 8 * 2**30)
    half.assign([Slot("0", 1, None, frozenset({BACK}), writable=frozenset({BACK}))])
    features = ahead([(device, FRONT)], EXAMPLES[:1])
    update = device.train_step("c", BACK, "t", features)
    with pytest.raises(EngineError, match="applied in 32 bits"):
        half.apply_update(BACK, [update], RATE)
    with pytest.raises(EngineError, match="computed in 32 bits"):
        half.train_step("c", BACK, "t", features)
    half.assign([])
