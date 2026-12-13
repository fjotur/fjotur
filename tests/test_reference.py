"""The reference computed a layer at a time gives what the library gives
running the whole model at once.

Skipped unless torch and transformers are installed and the small model is
on this machine.
"""

import pathlib

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from fjotur.reference import lead_layer_by_layer  # noqa: E402

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS = [[151644, 872, 198, 3838, 374, 264, 30863, 30, 151645, 198, 151644, 77091, 198],
           [785, 6722, 315, 9625, 374], [151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198]]
STEPS = 4


@pytest.fixture(scope="module")
def directory():
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(REPO, "config.json")
    if not isinstance(found, str):
        pytest.skip(f"{REPO} is not on this machine")
    return pathlib.Path(found).parent


def whole(directory, precision, written=None):
    """The library on the whole model: the prompt in one pass, then a token a pass, remembering as it goes."""
    model = transformers.AutoModelForCausalLM.from_pretrained(directory, torch_dtype=getattr(torch, precision), local_files_only=True)
    model.eval()
    texts, scores = [], []
    with torch.no_grad():
        for number, prompt in enumerate(PROMPTS):
            feed, past, tokens, mine = torch.tensor([prompt]), None, [], []
            for step in range(STEPS):
                out = model(feed, past_key_values=past, use_cache=True)
                past, last = out.past_key_values, out.logits[0, -1].to(torch.float64)
                mine.append(last)
                token = int(last.argmax()) if written is None else written[number][step]
                tokens.append(token)
                feed = torch.tensor([[token]])
            texts.append(tokens)
            scores.append(mine)
    return texts, scores


def test_a_layer_at_a_time_gives_the_scores_of_the_whole_model_at_once(directory):
    theirs_text, theirs = whole(directory, "float64")
    mine_text, mine = lead_layer_by_layer(directory, PROMPTS, STEPS)
    assert mine_text == theirs_text
    worst = max(float((torch.tensor(list(a), dtype=torch.float64) - b).abs().max())
                for prompt_a, prompt_b in zip(mine, theirs) for a, b in zip(prompt_a, prompt_b))
    assert worst < 1e-9  # the same arithmetic in the same order: nothing but the last digits can differ


def test_it_follows_a_given_text_at_another_precision(directory):
    text, _ = whole(directory, "float64")
    _, theirs = whole(directory, "float32", written=text)
    followed, mine = lead_layer_by_layer(directory, PROMPTS, STEPS, precision="float32", written=text)
    assert followed == text
    worst = max(float((torch.tensor(list(a), dtype=torch.float64) - b).abs().max())
                for prompt_a, prompt_b in zip(mine, theirs) for a, b in zip(prompt_a, prompt_b))
    assert worst < 1e-3
