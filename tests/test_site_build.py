"""The site's pages are made from site/template; these check the committed pages are what it makes, and that each one
carries its words in the HTML for readers that do not run scripts."""

import importlib.util
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"
_spec = importlib.util.spec_from_file_location("site_build", SITE / "build.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


def test_committed_pages_are_what_the_template_makes():
    for name, text in build.outputs(SITE).items():
        assert (SITE / name).read_text(encoding="utf-8") == text, f"{name} is stale; run python3 site/build.py"


def test_every_page_has_its_words_its_languages_and_no_placeholder():
    files = build.outputs(SITE)
    for lang, path in build.PATHS.items():
        html = files[(path.strip("/") + "/" if path != "/" else "") + "index.html"]
        assert f'<html lang="{lang}">' in html
        assert "{{" not in html
        assert "[data-contact hidden]" not in html, "the script's selector was rewritten along with the tags"
        assert html.count(" data-contact hidden") == 3
        assert not re.search(r'data-t="[^"]+"[^>]*></', html), "an element was left without its words"
        assert html.count('rel="alternate" hreflang=') == len(build.PATHS) + 1
        assert f'<link rel="canonical" href="{build.ORIGIN}{path}">' in html


def test_a_language_missing_a_word_is_refused():
    template = '<h1 data-t="title"></h1> version: "v1.0.0"'
    try:
        build.page(template, {"en": {}}, "en")
    except KeyError as e:
        assert "title" in str(e)
    else:
        raise AssertionError("a page was made with a word missing")
