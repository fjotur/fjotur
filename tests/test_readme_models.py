"""The README's table of models says what the catalog says: every model the app ships, by the name a command takes, with
its download, and suggests no less for one machine alone than Fjotur itself asks for there, in both languages."""

import pathlib
import re

import pytest

from fjotur.host.memory import up_to_a_tenth
from fjotur.host.no_pool import least_gib
from fjotur.host.plan import Unit
from fjotur.models import catalog

ROOT = pathlib.Path(__file__).resolve().parent.parent


def rows(name: str) -> dict[str, tuple[str, str]]:
    text = (ROOT / name).read_text(encoding="utf-8")
    found = re.findall(r"^\| `([^`]+/[^`]+)`[^|]*\| ([^|]+) \| ([^|]+) \|", text, re.M)
    return {model: (download, lend) for model, download, lend in found}


def test_both_languages_give_the_same_figures():
    assert rows("README.md") == rows("README.zh-TW.md")


@pytest.mark.parametrize("name", ["README.md", "README.zh-TW.md"])
def test_the_table_of_models_is_the_catalogs(name, tmp_path):
    shipped, said = catalog.shipped(), rows(name)
    assert set(said) == set(shipped)
    for model, facts in shipped.items():
        gb = facts.whole.size / 1e9
        download, lend = said[model]
        assert download == (f"{gb:.1f} GB" if gb < 10 else f"{gb:.0f} GB"), model
        for memory in (8, 16, 32, 64):  # the more a machine has, the more its host leaves free
            least = least_gib(facts, (Unit("cpu", "whole", memory_gib=1.0),), catalog.Shelf(tmp_path), memory << 30)
            assert float(lend.removesuffix(" GiB")) >= up_to_a_tenth(least), f"{model} on a machine with {memory} GiB"
