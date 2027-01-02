// The Models page, drawn from the made-up pool: what is said of a model that is slow without an NVIDIA card.
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, expect, test } from "vitest";
import type { Api } from "./api";
import { ApiProvider } from "./data";
import type { Catalog, ModelRoles, Pool, Status } from "./host";
import { startI18n } from "./i18n";
import { Models } from "./pages/Models";
import madeUpCatalog from "../public/mock/catalog.json";
import madeUpPool from "../public/mock/pool.json";
import madeUpStatus from "../public/mock/status.json";

beforeAll(() => void startI18n("en"));

const SLOW = "Qwen/Qwen3.8-27B", WORDS = "Writes slowly without an NVIDIA card that can hold all of it";

// The names of the models beside which the page says it.
const saidOf = (catalog: Catalog, models: Record<string, ModelRoles> = {}, served?: string) => {
  const pool = structuredClone(madeUpPool) as unknown as Pool;
  if (served) pool.models = { [served]: Object.values(pool.models!)[0] };
  const status = { ...madeUpStatus, at: Date.now() / 1000, models } as unknown as Status;
  const client = new QueryClient();
  for (const [key, data] of Object.entries({ status, pool, catalog, batches: [] })) client.setQueryData([key], data);
  const html = renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(Models) })));
  return html.split('<div class="name">').slice(1).filter((row) => row.includes(WORDS)).map((row) => row.slice(0, row.indexOf("<")));
};

test("a model the catalog says is slow without a card has it said beside it, downloaded or not, and while it runs", () => {
  const catalog = madeUpCatalog as unknown as Catalog;
  expect(saidOf(catalog)).toEqual(["Qwen3.8-27B"]);
  expect(saidOf(catalog, { [SLOW]: { whole: { state: "downloading", done_bytes: 1, total_bytes: 4 } } } as never)).toEqual(["Qwen3.8-27B"]);
  expect(saidOf(catalog, { [SLOW]: { whole: { state: "ready" } } } as never)).toEqual(["Qwen3.8-27B"]);
  expect(saidOf(catalog, { [SLOW]: { whole: { state: "ready" } } } as never, SLOW)).toEqual(["Qwen3.8-27B"]);
});

test("where the catalog does not say so, as an older host's does not, nothing is said", () => {
  const catalog = structuredClone(madeUpCatalog) as unknown as Catalog;
  delete catalog.models[SLOW].slow_without_card;
  expect(saidOf(catalog)).toEqual([]);
});
