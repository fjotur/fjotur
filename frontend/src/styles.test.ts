// The style sheet's rules for an answer's Markdown, read as a browser reads them: a comment set between two selectors
// once joined two rules into one, and code lost its indent.
import { expect, test } from "vitest";
import sheet from "./styles.css?raw";

test("the sheet is there to be read", () => expect(sheet).toContain(".md p"));

// What the sheet's rules outside any @media say of one selector, the later over the earlier.
function said(selector: string): Record<string, string> {
  const out: Record<string, string> = {};
  const flat = sheet.replace(/\/\*[\s\S]*?\*\//g, "").replace(/@[^{;]+\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}/g, "");
  for (const [, selectors, body] of flat.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (!selectors.split(/,(?![^(]*\))/).some((s) => s.trim() === selector)) continue;
    for (const line of body.split(";")) {
      const at = line.indexOf(":");
      if (at > 0) out[line.slice(0, at).trim()] = line.slice(at + 1).trim();
    }
  }
  return out;
}

test("the line ends a model writes are kept in its paragraphs and list items alone, so code keeps its indent", () => {
  for (const s of [".md p", ".md li"]) expect(said(s)["white-space"], s).toBe("pre-line");
  for (const s of [".md", ".md pre", ".md pre code", ".md ul", ".md ol", ".md table", ".md blockquote"]) expect(said(s)["white-space"], s).toBeUndefined();
});

test("a list item that holds blocks of its own does not show the line ends between them", () => {
  expect(said(".md li:has(> :is(p, ul, ol, pre, blockquote, table))")["white-space"]).toBe("normal");
});

test("every block of an answer has room below it", () => {
  for (const s of [".md p", ".md ul", ".md ol", ".md pre", ".md table", ".md blockquote"]) expect(said(s).margin, s).toBe("0 0 16px");
});
