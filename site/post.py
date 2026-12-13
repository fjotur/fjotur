"""Turn a post written in Markdown (docs/posts/<name>.md) into its page on the site, site/blog/<name>/index.html.

    python site/post.py docs/posts/same-bits.md --date 2026-12-08

The page is static like the rest of the site: no script, no font or file from anyone else. Only the Markdown a post
uses is read: headings, paragraphs, lists, tables, fenced code, and inline code, bold, italics and links. Anything else
is kept as text, escaped, so a slip shows on the page rather than injecting markup.
"""

from __future__ import annotations

import argparse
import html
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = HERE / "post.html"

_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")
_SAFE_URL = re.compile(r"^(https?://|mailto:|/|#|\.\.?/)")


def _spans(text: str) -> str:
    """Code spans, bold and italics. Code spans are cut out first so nothing inside them is read as emphasis."""
    out = []
    for i, piece in enumerate(_CODE.split(text)):
        if i % 2:
            out.append(f"<code>{html.escape(piece)}</code>")
            continue
        piece = html.escape(piece, quote=False)
        piece = _BOLD.sub(r"<strong>\1</strong>", piece)
        piece = _ITALIC.sub(r"<em>\1</em>", piece)
        out.append(piece)
    return "".join(out)


def inline(text: str) -> str:
    """Inline Markdown to HTML. A link's text may hold code; a link written inside a code span stays code."""
    codes = [m.span() for m in _CODE.finditer(text)]
    out, pos = [], 0
    for m in _LINK.finditer(text):
        if any(a <= m.start() < b for a, b in codes) or not _SAFE_URL.match(m.group(2)):
            continue
        out.append(_spans(text[pos:m.start()]))
        out.append(f'<a href="{html.escape(m.group(2))}">{_spans(m.group(1))}</a>')
        pos = m.end()
    out.append(_spans(text[pos:]))
    return "".join(out)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def render(markdown: str) -> tuple[str, str, str]:
    """(title, first paragraph as plain text, body HTML). The first `# ` heading is the title, not part of the body."""
    lines = markdown.replace("\r\n", "\n").split("\n")
    title, description, body = "", "", []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            lang = line[3:].strip()
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            cls = f' class="language-{html.escape(lang)}"' if lang else ""
            body.append(f"<pre><code{cls}>{html.escape(chr(10).join(code))}</code></pre>")
            continue
        heading = re.match(r"^(#{1,3}) (.+)$", line)
        if heading:
            level, text = len(heading.group(1)), heading.group(2).strip()
            if level == 1 and not title:
                title = text
            else:
                body.append(f"<h{level}>{inline(text)}</h{level}>")
            i += 1
            continue
        if line.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i])
                i += 1
            head, rest = _cells(rows[0]), rows[1:]
            if rest and re.fullmatch(r"[\s|:-]+", rest[0]):
                rest = rest[1:]
            table = ["<table><thead><tr>", *(f"<th>{inline(c)}</th>" for c in head), "</tr></thead><tbody>"]
            for row in rest:
                table += ["<tr>", *(f"<td>{inline(c)}</td>" for c in _cells(row)), "</tr>"]
            table.append("</tbody></table>")
            body.append("<div class=\"table\">" + "".join(table) + "</div>")
            continue
        item = re.match(r"^(\s*)([-*]|\d+\.) (.+)$", line)
        if item:
            ordered = item.group(2)[0].isdigit()
            items: list[str] = []
            while i < len(lines):
                m = re.match(r"^(\s*)([-*]|\d+\.) (.+)$", lines[i])
                if m and m.group(2)[0].isdigit() == ordered:
                    items.append(m.group(3))
                elif lines[i].startswith(("  ", "\t")) and items and lines[i].strip():
                    items[-1] += " " + lines[i].strip()  # the item goes on, indented, on the next line
                else:
                    break
                i += 1
            tag = "ol" if ordered else "ul"
            body.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,3} |```|\s*\||\s*([-*]|\d+\.) )", lines[i]):
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        if not description:
            description = re.sub(r"\s+", " ", re.sub(r"[`*]|\[([^\]]+)\]\([^)]+\)", r"\1", text)).strip()
        body.append(f"<p>{inline(text)}</p>")
    return title, description, "\n".join(body)


def page(markdown: str, date: str, template: str) -> str:
    title, description, body = render(markdown)
    if not title:
        raise ValueError("a post starts with its title as a `# ` heading")
    if len(description) > 300:
        description = description[:297].rsplit(" ", 1)[0] + "…"
    return (template.replace("{{title}}", html.escape(title))
                    .replace("{{description}}", html.escape(description))
                    .replace("{{date}}", html.escape(date))
                    .replace("{{body}}", body))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Write a post's page on the site.")
    parser.add_argument("source", type=pathlib.Path, help="the post, docs/posts/<name>.md")
    parser.add_argument("--date", required=True, help="the day it is published, YYYY-MM-DD")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="default: site/blog/<name>/index.html")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date):
        print("--date is YYYY-MM-DD", file=sys.stderr)
        return 2
    out = args.out or HERE / "blog" / args.source.stem / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(args.source.read_text(encoding="utf-8"), args.date, TEMPLATE.read_text(encoding="utf-8")),
                   encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
