"""How the folders here were made: a small model of made-up weights of each family named below, as
``tests/test_transformers_engine.py`` makes it, and what mlx_lm's own writing of the family makes of one text. Kept so
that the transformers engine is set beside another implementation where mlx_lm does not run: on Linux, and on an
NVIDIA card. Run on an Apple machine:

    PYTHONPATH=src:tests python tests/small_originals/made_by.py
"""

import importlib.metadata
import json
import pathlib
import shutil
import tempfile

import numpy as np
import torch
import transformers
from test_transformers_engine import FAMILIES, TEXT, by_mlx

NAMES = {"Muse Glimmer": "muse_glimmer", "Qwen3.5 MoE": "qwen3_5_moe"}

if __name__ == "__main__":
    for family, name in NAMES.items():
        cls, config, given = FAMILIES[family]
        torch.manual_seed(3)
        model = getattr(transformers, cls)(getattr(transformers, config)(**json.loads(json.dumps(given))))
        folder = pathlib.Path(__file__).resolve().parent / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        with tempfile.TemporaryDirectory() as made:
            model.save_pretrained(made)
            for file in ("config.json", "model.safetensors"):
                shutil.copyfile(pathlib.Path(made) / file, folder / file)
        scores = by_mlx(str(folder))
        np.savez_compressed(folder / "scores.npz", text=np.array(TEXT), scores=scores)
        by = {package: importlib.metadata.version(package) for package in ("mlx", "mlx-lm", "transformers", "torch")}
        (folder / "by.json").write_text(json.dumps(by, indent=1) + "\n")
        print(name, scores.shape, by)
