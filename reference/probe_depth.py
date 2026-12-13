"""How deep must the layer-timing probe go for its prediction to match writing?

Placement predicts what a token costs on a device from three numbers the
layer timing gives: per layer, per pass, and to choose a token. The per-layer
number comes from two probes, one layer deep and several layers deep. This
runs the timing at several depths of the second probe and sets each
prediction for the whole model beside what the device actually takes per
token when it writes alone.

    uv run --group mlx --group torch python reference/probe_depth.py
"""

import os

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef
from fjotur.engines.chat import ChatCodec
from fjotur.measure import time_concurrency, time_layers

DEPTHS = (2, 4, 8, 12, 16, 24)


def subjects():
    import torch

    from fjotur.engines.mlx import MlxEngine
    from fjotur.engines.torch import TorchEngine

    yield "mlx, 0.5B as stored", MlxEngine(), "Qwen/Qwen2.5-0.5B-Instruct", 24
    yield "mlx, 0.5B in 4 bits", MlxEngine(), "mlx-community/Qwen2.5-0.5B-Instruct-4bit", 24
    yield "mlx, 1.5B in 4 bits", MlxEngine(), "mlx-community/Qwen2.5-1.5B-Instruct-4bit", 28
    graphics = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None
    if graphics:
        yield f"torch on {graphics}, 0.5B as stored", TorchEngine(graphics, "bfloat16"), "Qwen/Qwen2.5-0.5B-Instruct", 24


def main():
    for label, engine, repo, layers in subjects():
        agent = DeviceAgent("d", engine, 16 * 2**30)
        codec = ChatCodec(repo)
        prompts = [list(codec.encode(q)) for q in ("Explain why the sky is blue.", "What is a mutex?")]
        alone = time_concurrency(agent, ChunkRef(repo), prompts, batch=False, counts=(1,)).curve.ms_per_token[1]
        print(f"{label}: writes alone at {alone:.2f} ms per token")
        for depth in DEPTHS:
            t = time_layers(agent, repo, layers, layers=depth)
            predicted = t.ms_per_pass + layers * t.ms_per_layer + t.ms_to_score
            print(f"  probe {depth:2d} layers deep: per layer {t.ms_per_layer:.3f}, per pass {t.ms_per_pass:.3f}, to choose "
                  f"{t.ms_to_score:.3f} -> predicted {predicted:.2f} ms ({predicted / alone - 1:+.0%}); "
                  f"the scoring pass alone took {min(t.samples['score']):.2f} ms")
        agent.assign([])
    print("load average", round(os.getloadavg()[0], 1))


if __name__ == "__main__":
    main()
