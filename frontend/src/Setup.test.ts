// The screen that makes a pool, drawn from what the host really says while one is being made.
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, expect, test } from "vitest";
import type { Api } from "./api";
import { Boundary } from "./Boundary";
import { ApiProvider } from "./data";
import { startI18n } from "./i18n";
import { Setup } from "./pages/Setup";

beforeAll(() => void startI18n("en"));

// All there is in it once the host has started again as the driver of the pool being made (docs/web-api.md).
const HELD = { stage: "creating", machine: { name: "mini" }, models: [], creating: { model: "a/small", step: "measuring", started_at: 0, error: { code: "held", for: "memory", error: "0.0 GiB short of what the owner keeps" } } };
const page = (status: object | null) => {
  const client = new QueryClient();
  client.setQueryData(["setup"], HELD);
  if (status) client.setQueryData(["status"], status);
  return renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(Setup) })));
};

test("a model stopped for memory while the pool is made leaves the screen standing, with the amount its owner may lower", () => {
  const html = page({ machine: "mini", yield: { memory: { keep_free_gib: null, keep_free_default_gib: 4, total_gib: 5.8 } } });
  expect(html.match(/<input[^>]*type="number"[^>]*>/)?.[0]).toContain('placeholder="4"');
  const said = html.replace(/<[^>]*>/g, "");
  expect(said).toContain("has stepped aside for now"); // and why
  for (const nothing of [null, { machine: "mini" }, { machine: "mini", yield: { memory: null } }]) expect(page(nothing), JSON.stringify(nothing)).toMatch(/<input(?![^>]*placeholder)[^>]*type="number"/); // no amount to show, and still one to give
});

test("a screen that cannot be drawn has something else in its place", () => {
  const one = new Boundary({ children: "the screen", instead: "something else" });
  expect(one.render()).toBe("the screen");
  one.state = Boundary.getDerivedStateFromError();
  expect(one.render()).toBe("something else");
});
