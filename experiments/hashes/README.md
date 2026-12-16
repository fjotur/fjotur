# Lines to hold a device to

For each model: the texts that are read, as tokens (no tokenizer is needed), and the lines `experiments/device_hashes.py`
gave for them here. Run on any device, with any cut, every line is to be the same:

    python experiments/device_hashes.py MODEL.npz --texts experiments/hashes/MODEL.texts.json --long long \
        --kept experiments/hashes/MODEL.kept.json

It says which lines are as kept and ends with 1 if one is not. `--cuts 2,11,20,29` cuts the model into parts that hand
the stream on as parts on different machines do, and `--card 20:29` gives those layers to a card; the stream at a cut is
compared where the kept lines have that cut.

| model file of whole numbers | what the file holds | size | the lines were found on |
|---|---|---|---|
| `Qwen--Qwen2.5-1.5B-Instruct.npz` | `c6811309e945a35f` | 1.67 GiB | an Arm processor (whole, and cut in four), an x86 processor and a card |
| `Qwen--Qwen4-35B-A3B.npz` (experts kept in 3 bits) | `8273d159d573e496` | 28.31 GiB | an Arm processor (whole, and cut in five), an x86 processor, and one card taking layers 2 to 10, 11 to 19, 20 to 28 and 29 to 39 in turn |

The first line is what the file holds: the others can only be the same on the same file. (The 1.5B file's table of
turnings reaches 8,192 positions; the file before it, `013e504caa79d2ca`, reached 2,048 and gives the same other
lines.) The long texts are stretches
of `docs/cores.md`.

## The same request in floating point

`experiments/float_hashes.py` gives the 1.5B model's request to the engine's floating-point core on the original
weights, and keeps the numbers a run gives, so that runs on two devices can be set side by side (`--compare`):

    python experiments/float_hashes.py Qwen/Qwen2.5-1.5B-Instruct --texts experiments/hashes/Qwen--Qwen2.5-1.5B-Instruct.texts.json \
        --prompts experiments/hashes/Qwen--Qwen2.5-1.5B-Instruct.prompts.json --device cpu --threads 8 --out OUT/NAME
    python experiments/float_hashes.py --compare OUT/NAME OUT/OTHER

`--device` is `cpu`, `mps` or `cuda`; `--dtype` is `float32` (the default) or `bfloat16`. The prompts are the eight
conversations the closeness of a model is read on, each up to where its last answer begins. What one Mac gave is in
`results/float-control/`.

