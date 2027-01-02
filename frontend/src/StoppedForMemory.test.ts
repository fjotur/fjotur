// What a machine short of memory says of its model: stopped, or not started yet since Fjotur was.
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, expect, test } from "vitest";
import { startI18n } from "./i18n";
import { StoppedForMemory } from "./parts";
import type { Stopped } from "./view";

beforeAll(() => void startI18n("en"));

const lacking = { lacksGib: 1.3, againAt: null, short: null };
const notStarted = { freeGib: 3.6, lacksGib: 1.3, keep: { gib: 2, typed: 2, effect: "stops" as const }, close: true, unfit: false };
const words = (stopped: Stopped, own: boolean) =>
  renderToStaticMarkup(createElement(StoppedForMemory, { stopped, ...(own ? { keepLess: () => {}, adjust: "adjust" } : {}) })).split(/<[^>]*>/).filter(Boolean);

test("a model that has not started is not said to have stopped, and its owner can keep less with one press", () => {
  expect(words({ ...lacking, notStarted }, true)).toEqual(["The model starts once there&#x27;s enough memory", "3.6 GB of memory is free now, 1.3 GB short. You can close some programs first.", "Keep only 2 GB for myself", "The model stops by itself when memory runs low"]);
});

test("keeping less is the main button there", () => {
  expect(renderToStaticMarkup(createElement(StoppedForMemory, { stopped: { ...lacking, notStarted }, keepLess: () => {} }))).toContain('class="way primary"');
});

test("on another machine it says what is lacking, with nothing to press: what is kept there is its owner's to choose", () => {
  expect(words({ ...lacking, notStarted }, false)).toEqual(["The model starts once there&#x27;s enough memory", "1.3 GB of memory short"]);
});

test("where keeping less would not do there is no button for it, and once there is room there is nothing to do", () => {
  expect(words({ ...lacking, notStarted: { ...notStarted, keep: null } }, true)).toHaveLength(2);
  expect(words({ lacksGib: null, againAt: null, short: null, notStarted: null }, true)).toEqual(["There&#x27;s enough memory now. If it stays that way for a minute, the model starts"]);
});

test("one that was stopped is still said to be, with the way to what is kept", () => {
  expect(words(lacking, true)).toEqual(["Model stopped", "1.3 GB of memory short", "adjust"]);
});
