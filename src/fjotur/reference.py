"""A reference for the tolerance test that does not need the model in memory.

The tolerance test sets a device's scores against those of other code
computing the same weights at higher precision (``tolerance``). Holding a
whole model in 64 bits takes four times what its 16-bit files take, which
for anything but a small model is more memory than any machine here has.

This computes the same thing one layer at a time: every prompt is taken
through layer 0, then that layer's weights are let go and layer 1's are
read from the files, and so on. Only one layer, the token table and what
each prompt's layers remember are ever in memory. The layers themselves are
the transformers library's own code for this kind of model, as are the
position encoding and the mask; what is written here is only the order in
which they are applied, and that is checked against the library running the
whole model at once (``tests/test_reference.py``).

It is slow: it computes on the processor, and every token written after the
prompt costs a walk through all the files again. It is run once per model.

Needs torch, transformers and safetensors, which the rest of the package
does not; they are imported when it is called.
"""

from __future__ import annotations

import pathlib
from array import array
from collections.abc import Callable, Sequence


def lead_layer_by_layer(
    directory: pathlib.Path,
    prompts: Sequence[Sequence[int]],
    steps: int,
    *,
    precision: str = "float64",
    written: Sequence[Sequence[int]] | None = None,
    said: Callable[[str], None] | None = None,
) -> tuple[list[list[int]], list[list[array]]]:
    """Write ``steps`` tokens after each prompt, always the best-scoring one,
    and give them with the scores at every position: what ``tolerance.lead``
    gives, computed a layer at a time from the files in ``directory``. With
    ``written``, those tokens are read in place of its own choices (a
    yardstick following a reference's text). Each prompt is read in one
    pass and every token after it in a pass of its own."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen2 import modeling_qwen2 as library

    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    if config.model_type != "qwen2":
        raise ValueError(f"{directory.name}: a {config.model_type} model; this walks models laid out as Qwen2 is")
    # Which attention code runs, and the mask it is given, are said outright. Left unsaid, a
    # configuration read by itself gets the plain code with no mask at all, and every position
    # would see the ones after it; the library only sets this when it loads a whole model.
    # (Not the library's "eager" code: that turns the scores into weights in 32 bits whatever
    # the model is computed in, which is the precision a reference exists to do better than.)
    config._attn_implementation = "sdpa"
    dtype = getattr(torch, precision)
    where = {}
    for path in sorted(pathlib.Path(directory).glob("*.safetensors")):
        with safe_open(path, "pt") as opened:
            where.update({name: path for name in opened.keys()})

    def stored(name: str):
        with safe_open(where[name], "pt") as opened:
            return opened.get_tensor(name).to(dtype)

    table = stored("model.embed_tokens.weight")
    head = table if getattr(config, "tie_word_embeddings", False) and "lm_head.weight" not in where else stored("lm_head.weight")
    norm = library.Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dtype)
    norm.load_state_dict({"weight": stored("model.norm.weight")})
    positions_of = library.Qwen2RotaryEmbedding(config=config)
    layer = library.Qwen2DecoderLayer(config, 0).to(dtype).eval()
    names = list(layer.state_dict())
    remembered = [DynamicCache() for _ in prompts]
    read = [0] * len(prompts)

    def one_pass(feeds: Sequence[Sequence[int]]) -> list[array]:
        hidden, masks, places, encodings = [], [], [], []
        for number, tokens in enumerate(feeds):
            h = table[torch.tensor(list(tokens))][None]
            place = torch.arange(read[number], read[number] + len(tokens))[None]
            # Each new position sees everything before it and itself: nothing after. Added to the
            # scores before they are turned into weights, so "not seen" is minus infinity.
            seen, new = read[number], len(tokens)
            mask = torch.zeros(1, 1, new, seen + new, dtype=dtype)
            mask[0, 0] = torch.triu(torch.full((new, seen + new), float("-inf"), dtype=dtype), diagonal=seen + 1)
            masks.append(mask)
            encodings.append(positions_of(h, place))
            hidden.append(h)
            places.append(place)
        for index in range(config.num_hidden_layers):
            layer.load_state_dict({name: stored(f"model.layers.{index}.{name}") for name in names})
            layer.self_attn.layer_idx = index  # where this layer keeps what it remembers
            for number in range(len(feeds)):
                hidden[number] = layer(
                    hidden[number], attention_mask=masks[number], position_ids=places[number], cache=remembered[number],
                    use_cache=True, position_embeddings=encodings[number],
                )
            if said is not None:
                said(f"layer {index + 1} of {config.num_hidden_layers}")
        scores = []
        for number, tokens in enumerate(feeds):
            read[number] += len(tokens)
            last = norm(hidden[number])[0, -1] @ head.T
            scores.append(array("d", last.to(torch.float64).numpy().tobytes()))
        return scores

    texts: list[list[int]] = [[] for _ in prompts]
    every: list[list[array]] = [[] for _ in prompts]
    feeds = [list(prompt) for prompt in prompts]
    with torch.no_grad():
        for step in range(steps):
            scores = one_pass(feeds)
            feeds = []
            for number, mine in enumerate(scores):
                every[number].append(mine)
                token = written[number][step] if written is not None else max(range(len(mine)), key=mine.__getitem__)
                texts[number].append(int(token))
                feeds.append([int(token)])
    return texts, every
