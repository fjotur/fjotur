"""Make the site's pages from one template and one file of words.

Every language gets its own page with its words already in the HTML, so a search engine or an AI crawler that does
not run scripts reads the same page a visitor sees. The same words feed the sitemap and llms.txt.

    python3 site/build.py          # writes the pages next to this file
    python3 site/build.py --check  # exits 1 if the committed pages are not what the template makes
"""

import html
import json
import re
import sys
from pathlib import Path

ORIGIN = "https://fjotur.com"
SOURCE = "https://github.com/fjotur/fjotur"
# English is the default page at the root; each other language has its own folder.
PATHS = {"en": "/", "zh-Hant": "/zh-hant/", "zh-Hans": "/zh-hans/", "ja": "/ja/"}
OG_LOCALE = {"en": "en_US", "zh-Hant": "zh_TW", "zh-Hans": "zh_CN", "ja": "ja_JP"}
FILLED = re.compile(r'(<([a-z0-9]+)\b[^>]*\bdata-t="([A-Za-z0-9]+)"[^>]*>)(</\2>)')


def head(lang, words, version):
    """The <head> lines that tell crawlers and link previews what this page is and where its other languages are."""
    url = ORIGIN + PATHS[lang]
    title = f"Fjotur — {words['title']}"
    e = lambda s: html.escape(s, quote=True)
    lines = [
        f"<title>{e(title)}</title>",
        f'<meta name="description" content="{e(words["lead"])}">',
        f'<link rel="canonical" href="{url}">',
    ]
    lines += [f'<link rel="alternate" hreflang="{l}" href="{ORIGIN}{p}">' for l, p in PATHS.items()]
    lines.append(f'<link rel="alternate" hreflang="x-default" href="{ORIGIN}/">')
    lines += [
        '<meta property="og:type" content="website">',
        '<meta property="og:site_name" content="Fjotur">',
        f'<meta property="og:title" content="{e(title)}">',
        f'<meta property="og:description" content="{e(words["lead"])}">',
        f'<meta property="og:url" content="{url}">',
        f'<meta property="og:locale" content="{OG_LOCALE[lang]}">',
        f'<meta property="og:image" content="{ORIGIN}/og.png">',
        '<meta property="og:image:width" content="1200">',
        '<meta property="og:image:height" content="630">',
        '<meta name="twitter:card" content="summary_large_image">',
    ]
    app = {
        "@context": "https://schema.org",
        "@type": "SoftwareApplication",
        "name": "Fjotur",
        "description": words["lead"],
        "url": url,
        "inLanguage": lang,
        "applicationCategory": "DeveloperApplication",
        "operatingSystem": "macOS, Windows, Linux",
        "softwareVersion": version.removeprefix("v"),
        "downloadUrl": f"{SOURCE}/releases/latest",
        "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "sameAs": [SOURCE],
    }
    # "</" cannot appear inside a script element; JSON allows writing it as "<\/".
    lines.append('<script type="application/ld+json">' + json.dumps(app, ensure_ascii=False).replace("</", "<\\/")
                 + "</script>")
    return "\n".join(lines)


def page(template, strings, lang):
    """One language's page: the template with that language's words written in."""
    words = strings[lang]
    version = re.search(r'version: "(v[^"]+)"', template).group(1)
    missing = sorted({m.group(3) for m in FILLED.finditer(template)} - words.keys())
    if missing:
        raise KeyError(f"{lang} has no words for {missing}")
    out = FILLED.sub(lambda m: m.group(1) + html.escape(words[m.group(3)], quote=False) + m.group(4), template)
    if out.count('data-t="') != len(FILLED.findall(template)):
        raise ValueError("an element with data-t is not empty in the template, so its words would not be filled")
    page_data = {"lang": lang, "paths": PATHS, "copy": words["copy"], "copied": words["copied"], "answer": words["answer"]}
    swaps = {
        "{{lang}}": lang,
        "{{head}}": head(lang, words, version),
        "{{catalog}}": f"/catalog.html?lang={lang}",
        "{{page}}": json.dumps(page_data, ensure_ascii=False).replace("</", "<\\/"),
    }
    swaps.update({f"{{{{sel:{l}}}}}": (" selected" if l == lang else "") for l in PATHS})
    for k, v in swaps.items():
        out = out.replace(k, v)
    out = out.replace('data-link="source"', f'data-link="source" href="{SOURCE}"')
    # Shown by the script once /contact.json names an address; only the attribute in a tag, not the script's selectors.
    out = re.sub(r"(<[a-z0-9]+\b[^<>]*) data-contact\b", r"\1 data-contact hidden", out)
    if "{{" in out:
        raise ValueError(f"unfilled placeholder in {lang}: {re.search(r'{{[^}]*}}', out).group(0)}")
    return out


def sitemap():
    links = "".join(f'\n    <xhtml:link rel="alternate" hreflang="{l}" href="{ORIGIN}{p}"/>' for l, p in PATHS.items())
    urls = "".join(f"\n  <url>\n    <loc>{ORIGIN}{p}</loc>{links}\n  </url>" for p in PATHS.values())
    urls += f"\n  <url>\n    <loc>{ORIGIN}/catalog.html</loc>\n  </url>"
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">'
            f"{urls}\n</urlset>\n")


def llms(strings):
    """A short plain-text summary for language models (llmstxt.org), from the English page's own words."""
    w = strings["en"]
    lines = [
        "# Fjotur", "", f"> {w['title']}", "", w["lead"], "",
        f"- {w['f1t']}: {w['f1']}", f"- {w['f2t']}: {w['f2']}", f"- {w['f3t']}: {w['f3']}",
        f"- {w['f4t']}: {w['f4']}", f"- {w['f5t']}: {w['f5']}", "",
        f"{w['needTitle']}: {w['need']}", "",
        f"{w['freeTitle']}. {w['free']}", "",
        f"{w['teamTitle']}: {w['team']}", "",
        "## Links", "",
        f"- [README: install, quick start, models, how it works, limits]({SOURCE}#readme)",
        f"- [Source code]({SOURCE})",
        f"- [Releases]({SOURCE}/releases/latest)",
        f"- [Home page in English]({ORIGIN}/), [繁體中文]({ORIGIN}/zh-hant/), [简体中文]({ORIGIN}/zh-hans/), [日本語]({ORIGIN}/ja/)",
        "",
    ]
    return "\n".join(lines)


def outputs(site):
    """Every file this script makes, by its path under the site folder."""
    template = (site / "template" / "page.html").read_text(encoding="utf-8")
    strings = json.loads((site / "template" / "strings.json").read_text(encoding="utf-8"))
    files = {f"{p.strip('/') + '/' if p != '/' else ''}index.html": page(template, strings, l) for l, p in PATHS.items()}
    files["sitemap.xml"] = sitemap()
    files["llms.txt"] = llms(strings)
    return files


def main(argv):
    site = Path(__file__).resolve().parent
    files = outputs(site)
    if "--check" in argv:
        stale = [n for n, text in files.items()
                 if not (site / n).exists() or (site / n).read_text(encoding="utf-8") != text]
        if stale:
            print("out of date, run python3 site/build.py:", ", ".join(stale))
            return 1
        return 0
    for name, text in files.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text, encoding="utf-8")
    print("wrote", ", ".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
