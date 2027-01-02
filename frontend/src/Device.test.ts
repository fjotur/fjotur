// This machine's own screen: what it says of leaving the pool.
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, expect, test, vi } from "vitest";
import type { Api } from "./api";
import { ApiProvider } from "./data";
import type { Status } from "./host";
import { startI18n } from "./i18n";
import { Device } from "./pages/Device";

beforeAll(() => {
  vi.stubGlobal("location", { hash: "#/device" });
  void startI18n("en");
});

test("a machine may leave the pool, and the one that made it only end it", () => {
  const says = (driver: boolean) => {
    const client = new QueryClient();
    client.setQueryData(["status"], { machine: "mini", system: "Darwin", at: 0, driver, processes: {} } as unknown as Status);
    const html = renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(Device) })));
    return html.match(/<div class="told"><button[^>]*>(.*?)<\/button>/)?.[1];
  };
  expect([says(false), says(true)]).toEqual(["Leave the pool", "End the pool"]);
});
