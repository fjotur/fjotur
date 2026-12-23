// An answer's Markdown as it is drawn, where the page's own style draws the line ends too.
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import Markdown from "./Markdown";

const drawn = (text: string) => renderToStaticMarkup(createElement(Markdown, { text }));

test("a line broken by Markdown's rule is broken once, and one ended plainly keeps its end", () => {
  expect(drawn("one  \ntwo\\\nthree\nfour")).toBe('<div class="md"><p>one<br/>two<br/>three\nfour</p></div>');
});

test("code keeps every line end and space", () => {
  expect(drawn("```\na\n    b\n```")).toContain("a\n    b\n");
});
