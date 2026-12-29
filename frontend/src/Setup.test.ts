// The screen that makes a pool, drawn from what the host really says while one is being made.
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, expect, test } from "vitest";
import type { Api } from "./api";
import { Boundary } from "./Boundary";
import { ApiProvider } from "./data";
import i18n, { startI18n } from "./i18n";
import { Setup } from "./pages/Setup";
import { heldForMemory } from "./view";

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

test("about when the model is tried again is said, in every language, for as long as that is known", async () => {
  const at = new Date(2026, 11, 26, 3, 50).getTime() / 1000;
  const report = (back_after_s: number) => ({ machine: "mini", at, yield: { memory: { keep_free_gib: 2.5, keep_free_default_gib: 4, total_gib: 5.8, stepped_aside: { "mini.cpu": { for_s: 600 - back_after_s, back_after_s } } } } });
  for (const [lang, said] of [["en", "It tries again at about 04:00."], ["zh-Hant", "大約 04:00 會再試一次。"], ["zh-Hans", "大约 04:00 会再试一次。"], ["ja", "04:00 ごろにもう一度試します。"]] as const) {
    await i18n.changeLanguage(lang);
    expect(page(report(600))).toContain(said);
    expect(page(report(0))).not.toMatch(/\d\d:\d\d/); // then it is only memory it waits for
  }
  await i18n.changeLanguage("en");
});

test("how much is still short is said beside the amount, never as nothing, and why else memory is short in the same place", () => {
  const says = (short: object | null) => page({ machine: "mini", at: 1_800_000_000, yield: { memory: { keep_free_gib: 2.5, keep_free_default_gib: 4, total_gib: 5.8, stepped_aside: {}, short } } }).match(/<span class="muted small" aria-live="polite">(.*?)<\/span>/)?.[1];
  expect(says({ code: "below_keep", short_gib: 1.2 })).toBe("1.2 GB short of what you keep");
  expect(says({ code: "below_keep", short_gib: 0 })).toBe("0.1 GB short of what you keep");
  expect(says({ code: "pressure", level: "warn" })).toBe("the system says memory is tight");
  expect(says(null)).toBe("");
});

test("once the owner has set another amount, nothing more is said of the one before", () => {
  const said = (at: number, back_after_s: number, short_gib: number | null) => ({ at, yield: { memory: { short: short_gib === null ? null : { code: "below_keep", short_gib }, stepped_aside: { "mini.cpu": { for_s: 60, back_after_s } } } } }) as unknown as Parameters<typeof heldForMemory>[0];
  expect(heldForMemory(said(1000, 540, 1.2))).toEqual({ short: { code: "below_keep", short_gib: 1.2 }, againAt: 1540 });
  expect(heldForMemory(said(1000, 540, 1.2), 1001)).toEqual({ short: null, againAt: null }); // written before the change
  expect(heldForMemory(said(1003, 0, 0.3), 1001)).toEqual({ short: { code: "below_keep", short_gib: 0.3 }, againAt: null });
  expect(heldForMemory(said(1003, 0, null), 1001)).toEqual({ short: null, againAt: null }); // on its way back
  expect(heldForMemory(null)).toEqual({ short: null, againAt: null });
});

test("a pool not begun for want of memory is chosen for again, with how much is short, in every language", async () => {
  const setup = { stage: "no_pool", machine: { name: "mini", system: "Darwin", memory_total_gib: 16, available_gib: 5 }, network: { ready: true, problems: [] },
    memory: { keep_free_default_gib: 4, keep_free_gib: null, lend_at_most_gib: null, lendable_now_gib: 1, cards_gib: 0 },
    models: [{ name: "a/small", short: "small", size_gib: 0.6, needs_gib: 0.7, fits_here: true, downloaded: false, default: true }] };
  const drawn = (creating: object | null) => {
    const client = new QueryClient();
    client.setQueryData(["setup"], { ...setup, creating });
    return renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(Setup) })));
  };
  const refused = { model: "a/small", step: "starting", started_at: 0, error: { code: "does_not_fit", error: "a/small needs 0.8 GiB more memory free on this machine now", short_gib: 0.8 } };
  for (const [lang, said] of [["en", "small needs 0.8 GB more lent to fit."], ["zh-Hant", "還要再提供 0.8 GB，才放得下 small。"], ["zh-Hans", "还要再提供 0.8 GB，才放得下 small。"], ["ja", "small を載せるには、あと 0.8 GB の提供が必要です。"]] as const) {
    await i18n.changeLanguage(lang);
    expect(drawn(refused)).toContain(said);
    expect(drawn(refused)).toMatch(/<button class="primary">/); // and can be asked for again
    expect(drawn(null)).not.toContain(said);
    expect(drawn(refused)).toContain(i18n.t("setup.heldMemory")); // and what may be done, above the amount
    expect(drawn(null)).not.toContain(i18n.t("setup.heldMemory"));
  }
  await i18n.changeLanguage("en");
});

test("a screen that cannot be drawn has something else in its place", () => {
  const one = new Boundary({ children: "the screen", instead: "something else" });
  expect(one.render()).toBe("the screen");
  one.state = Boundary.getDerivedStateFromError();
  expect(one.render()).toBe("something else");
});
