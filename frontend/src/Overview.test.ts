// The Overview, drawn from the made-up pool: what is said of a machine that has gone quiet.
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, expect, test } from "vitest";
import type { Api } from "./api";
import { ApiProvider } from "./data";
import type { Pool, Status } from "./host";
import { startI18n } from "./i18n";
import { Overview } from "./pages/Overview";
import catalog from "../public/mock/catalog.json";
import madeUpPool from "../public/mock/pool.json";
import madeUpStatus from "../public/mock/status.json";

beforeAll(() => void startI18n("en"));

// The rows of the machine "pc", last heard of `ago` seconds since, while the model it holds layers of is loading.
const rows = (ago: number, driver = true) => {
  const now = Date.now() / 1000, pool = structuredClone(madeUpPool) as unknown as Pool, status = { ...madeUpStatus, at: now, driver } as unknown as Status;
  for (const m of Object.values(pool.machines!)) m.reported_at = now;
  pool.machines!.pc.reported_at = now - ago;
  for (const placed of Object.values(pool.models!)) placed.warmth = { state: "warming", since: now, idle_after_s: 900, eta_s: 8, devices: Object.fromEntries((placed.layers ?? []).map((r) => [r.device, { done: 1, total: 4, ready: false }])) } as typeof placed.warmth;
  const client = new QueryClient();
  for (const [key, data] of Object.entries({ status, pool, catalog, batches: [] })) client.setQueryData([key], data);
  const html = renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(Overview) })));
  return html.split('<div class="machine ').slice(1).map((r) => r.replace(/<!-- -->/g, "").replace(/<[^>]*>/g, "|").split("|").slice(1).filter((x) => x.trim()).map((x) => x.trim())).filter((r) => r[0].startsWith("pc"));
};

test("a machine that is here says how it loads, how far it is and what it holds; one gone quiet, only when it was last heard of", () => {
  const [card] = rows(1);
  expect(card).toEqual(expect.arrayContaining(["Loading 25%", "Wi-Fi · 9 ms round trip", "Layers 30–40"]));
  expect(rows(3600)).toEqual([["pc · RTX 4070 Ti", "10 GB", "Last known: 1 hr ago"], ["pc · Processor Intel Core i7-12700K", "16 GB", "Last known: 1 hr ago"]]);
});

test("after a day it can be taken out, once for the whole machine, and only on the driver", () => {
  const offered = (r: string[][]) => r.map((x) => x.includes("Remove"));
  expect([offered(rows(23 * 3600)), offered(rows(25 * 3600)), offered(rows(25 * 3600, false))]).toEqual([[false, false], [true, false], [false, false]]);
});

test("on a machine that was taken out it says so and how to join again, not that the pool cannot be reached", () => {
  const said = (code: string) => {
    const client = new QueryClient();
    for (const [key, data] of Object.entries({ status: { ...madeUpStatus, at: Date.now() / 1000, driver: false }, pool: { noPool: code, driver: "mini" }, catalog, batches: null })) client.setQueryData([key], data);
    return renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(Overview) })));
  };
  const notes = (html: string) => html.match(/<div class="notes">(.*?)<\/div><section/s)?.[1].replace(/<[^>]*>/g, "") ?? "";
  expect(notes(said("taken_out"))).toMatch(/^This computer was removed from the pool\. It needs a new invite code.*fjotur join/);
  expect(notes(said("driver_unreachable"))).toBe("Driver unreachable; showing this device only");
  // The words send people to "Add device" on the other computer, so there is none here to press instead.
  expect(["taken_out", "driver_unreachable"].map((code) => said(code).includes('href="#/add"'))).toEqual([false, true]);
});
