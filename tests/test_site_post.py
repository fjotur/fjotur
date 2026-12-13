"""A post's page is made from its Markdown with nothing but what the post uses, and nothing it writes can inject markup."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("site_post", Path(__file__).resolve().parent.parent / "site" / "post.py")
post = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(post)


def test_the_first_heading_is_the_title_and_the_first_paragraph_the_description():
    title, description, body = post.render("# A title\n\nFirst `line` of [it](https://x.y).\n\n## Next\n\nMore.\n")
    assert title == "A title"
    assert description == "First line of it."
    assert "<h1>" not in body and "<h2>Next</h2>" in body


def test_a_link_may_hold_code_and_a_link_inside_code_stays_code():
    assert post.inline("see [`a.py`](https://x.y/a.py)") == 'see <a href="https://x.y/a.py"><code>a.py</code></a>'
    assert post.inline("`[a](https://x.y)`") == "<code>[a](https://x.y)</code>"


def test_markup_is_escaped_and_odd_links_are_left_as_text():
    assert post.inline("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert "href" not in post.inline("[x](javascript:alert(1))")


def test_emphasis_lists_tables_and_code_blocks():
    _, _, body = post.render(
        "# T\n\n**bold** and *it* but 2*3*4 stays\n\n- one\n  goes on\n- two\n\n1. a\n2. b\n\n"
        "| A | B |\n| --- | --- |\n| `x` | y |\n\n```python\nif a < b:\n    pass\n```\n")
    assert "<strong>bold</strong> and <em>it</em> but 2*3*4 stays" in body
    assert "<ul><li>one goes on</li><li>two</li></ul>" in body
    assert "<ol><li>a</li><li>b</li></ol>" in body
    assert "<th>A</th>" in body and "<td><code>x</code></td>" in body and "---" not in body
    assert '<pre><code class="language-python">if a &lt; b:\n    pass</code></pre>' in body


def test_the_page_fills_the_template():
    text = post.page("# Hi & bye\n\nBody.\n", "2026-12-08", "<title>{{title}}</title>{{date}}|{{description}}|{{body}}")
    assert text == "<title>Hi &amp; bye</title>2026-12-08|Body.|<p>Body.</p>"
