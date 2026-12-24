"""The README's table of models says what the catalog says: every model the app ships, by the name a command takes, with
its download and the least to lend for it, in both languages."""

import math
import pathlib
import re

import pytest

from fjotur.host.no_pool import HEADROOM
from fjotur.models import catalog

ROOT = pathlib.Path(__file__).resolve().parent.parent


def rows(name: str) -> dict[str, tuple[str, str]]:
    text = (ROOT / name).read_text(encoding="utf-8")
    found = re.findall(r"^\| `([^`]+/[^`]+)`[^|]*\| ([^|]+) \| ([^|]+) \|", text, re.M)
    return {model: (download, least) for model, download, least in found}


@pytest.mark.parametrize("name", ["README.md", "README.zh-TW.md"])
def test_the_table_of_models_is_the_catalogs(name):
    shipped, said = catalog.shipped(), rows(name)
    assert set(said) == set(shipped)
    for model, facts in shipped.items():
        gb = facts.whole.size / 1e9
        download, least = said[model]
        assert download == (f"{gb:.1f} GB" if gb < 10 else f"{gb:.0f} GB"), model
        assert least == f"{math.ceil(facts.held(facts.whole) / 2**30 / HEADROOM * 10) / 10} GiB", model
