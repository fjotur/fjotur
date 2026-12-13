"""The icon's words, in the language the system is set to: the four the page has, English otherwise."""

from __future__ import annotations

import json
import pathlib
from typing import Callable, Iterable

WORDS = json.loads((pathlib.Path(__file__).with_name("words.json")).read_text(encoding="utf-8"))


def language(preferred: Iterable[str]) -> str:
    """The first of the system's preferred languages (``zh-TW``, ``zh_Hant_TW``, ``ja-JP``…) that the icon has words for."""
    for tag in preferred:
        parts = tag.replace("_", "-").split("-")
        first = parts[0].lower()
        if first == "zh":
            rest = {p.lower() for p in parts[1:]}
            return "zh-Hans" if rest & {"hans", "cn", "sg"} and "hant" not in rest else "zh-Hant"
        if first in WORDS:
            return first
    return "en"


def words_for(preferred: Iterable[str]) -> Callable[[str], str]:
    chosen = WORDS[language(preferred)]
    return lambda key: chosen.get(key) or WORDS["en"][key]
