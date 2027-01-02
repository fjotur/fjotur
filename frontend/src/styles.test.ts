// The style sheet's rules for an answer's Markdown, read as a browser reads them: a comment set between two selectors
// once joined two rules into one, and code lost its indent.
import { expect, test } from "vitest";
import picture from "./cardPicture.ts?raw";
import sheet from "./styles.css?raw";
import { WEIGHTS } from "./letters";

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

test("whatever is unseen until the mouse is over it is seen wherever a finger can press it", () => {
  // Without the steps of an animation, which end by themselves.
  const plain = sheet.replace(/\/\*[\s\S]*?\*\//g, "").replace(/@keyframes [^{]+\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}/g, "");
  const touch = [...plain.matchAll(/@media ([^{]+)\{((?:[^{}]*\{[^{}]*\})*)[^{}]*\}/g)].filter(([, when]) => when.split(",").some((q) => q.trim() === "(any-pointer: coarse)")).map(([, , rules]) => rules).join("\n");
  const unseen = [...plain.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter(([, , body]) => /(^|;|\s)(opacity: 0|visibility: hidden)\s*(;|$)/.test(body)).flatMap(([, selectors]) => selectors.split(",").map((s) => s.trim()));
  expect(unseen).toEqual(expect.arrayContaining([".handle", ".hover-actions .actions > :not(.shown)", ".chats .remove", ".answer-foot .acts"]));
  const shown = [...touch.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter(([, , body]) => body.includes("opacity: 1")).flatMap(([, selectors]) => selectors.split(",").map((s) => s.trim()));
  for (const s of unseen) expect(shown, s).toContain(s);
});

test("the page and the pool's card bring their own letters, in every weight they are drawn with, and none is looked for on the computer", () => {
  const faces = [...sheet.matchAll(/@font-face \{ font-family: Geist; font-weight: (\d+); font-display: block; src: url\("\.\/fonts\/[^"]+\.ttf"\); \}/g)].map(([, weight]) => Number(weight));
  const drawn = [...sheet.replace(/@font-face [^}]+\}/g, "").matchAll(/font-weight: (\w+)/g), ...picture.matchAll(/\bset\([^;]*?, (\d00)[,)]/g)].map(([, weight]) => Number(weight));
  expect(drawn.length).toBeGreaterThan(20);
  expect(faces).toEqual(WEIGHTS);
  expect(faces).toEqual(expect.arrayContaining(drawn));
  expect(sheet).not.toContain("local(");
  expect(sheet).toMatch(/--font: Geist, [^;]*system-ui, [^;]*sans-serif;/); // (where they do not come, the computer's own stand in)
});
