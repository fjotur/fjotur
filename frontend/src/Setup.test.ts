// The screen that makes a pool, as it opens: the amounts on it are the host's own.
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, expect, test } from "vitest";
import type { Api } from "./api";
import { Boundary } from "./Boundary";
import { ApiProvider } from "./data";
import type { Setup as SetupData, SetupMaking } from "./host";
import { startI18n } from "./i18n";
import { Setup, ShortOfMemory } from "./pages/Setup";
import type { Shortage } from "./view";
import { downloadedOf, setupFits, setupGroups, setupLayout, setupLendable, setupShort } from "./view";

beforeAll(() => void startI18n("en"));

// A computer with 6 GB: 5 are free, and its smallest model needs 2.5.
const small = (keptByDefault: number, smallest: Partial<SetupData["models"][number]>): SetupData => ({
  stage: "no_pool",
  machine: { name: "mini", system: "Linux", memory_total_gib: 6, available_gib: 5 },
  memory: { keep_free_default_gib: keptByDefault, keep_free_gib: null, lend_at_most_gib: null, lendable_now_gib: 5 - keptByDefault, cards_gib: 0 },
  network: { ready: true, problems: [] },
  models: [{ name: "a/small", short: "small", size_gib: 0.6, needs_gib: 2.5, fits_here: false, downloaded: false, default: true, ...smallest }],
  creating: null,
});
const said = (lacks_gib: number, keep_free_gib: number | null) => ({ available_gib: 5, lacks_gib, keep_free_gib, effect: keep_free_gib === null ? null : "stops" as const, closing_helps: true, unfit: false });
const page = (setup: SetupData | SetupMaking, status: object | null = null) => {
  const client = new QueryClient();
  client.setQueryData(["setup"], setup);
  if (status) client.setQueryData(["status"], status);
  return renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(Setup) }))).replace(/<!-- -->/g, "");
};
const opened = (setup: SetupData) => {
  const html = page(setup);
  const models = [...html.matchAll(/<label class="pick">.*?<\/label>/g)].map(([m]) => m.replace(/<[^>]*>/g, "|").split("|").filter(Boolean).at(-1));
  return {
    kept: html.match(/<input[^>]*type="number"[^>]*>/)?.[0].match(/placeholder="([^"]*)"/)?.[1],
    models,
    buttons: [...html.matchAll(/<button([^>]*)>(.*?)<\/button>/g)].filter(([, attributes]) => !attributes.includes("link")).map(([, attributes, words]) => [words, !/ disabled/.test(attributes)]),
  };
};

test("what is kept by default is what the host says, and with it the smallest model fits: there is only the pool to make", () => {
  expect(opened(small(2.5, { fits_here: true }))).toEqual({ kept: "2.5", models: ["Fits here"], buttons: [["Create", true]] });
});

test("until the host has counted what the machine can lend, none of its guesses is shown", () => {
  const setup = small(4, {});
  const counting = { ...setup, memory: { ...setup.memory, cards_gib: null } };
  expect(opened(counting)).toEqual({ kept: undefined, models: [], buttons: [] });
  expect(page(counting)).toContain("Checking how much memory this computer can lend");
  expect([setupLendable(counting, null), setupLendable(counting, 2), setupFits(counting.models[0], counting, null), setupFits(counting.models[0], counting, 2), setupShort(counting.models[0], counting, null), setupLayout(counting)]).toEqual([null, null, null, null, null, null]);
});

test("short of memory just now, a model says how much it lacks, and the button asks what to do about it", () => {
  const eight = (available_gib: number, lendable_now_gib: number, fits_here: boolean) => {
    const setup = small(4, { fits_here, shortage: fits_here ? null : said(3.5, null) });
    return opened({ ...setup, machine: { ...setup.machine, memory_total_gib: 8, available_gib }, memory: { ...setup.memory, lendable_now_gib } });
  };
  expect(eight(3, 0, false)).toEqual({ kept: "4", models: ["3.5 GB of memory short"], buttons: [["Create", true]] });
  expect(eight(6.6, 2.6, true)).toEqual({ kept: "4", models: ["Fits here"], buttons: [["Create", true]] });
});

test("one that keeping less makes room for is short of memory, and one that nothing here does needs another machine", () => {
  expect(opened(small(4, { shortage: said(1.5, 2) }))).toEqual({ kept: "4", models: ["1.5 GB of memory short"], buttons: [["Create", true]] });
  expect(opened(small(4, {}))).toEqual({ kept: "4", models: ["Needs more machines"], buttons: [["Create", true]] });
});

test("the model the host would serve is said to be recommended where it fits, and a computer that can hold only the smallest is told of none", () => {
  const said = (served: string) => {
    const setup = small(2.5, {});
    const model = (name: string, size_gib: number, fits_here = true) => ({ ...setup.models[0], name: `a/M1-${name}`, short: name, size_gib, fits_here, needs_gib: fits_here ? size_gib + 0.8 : 8, default: name === served });
    return opened({ ...setup, models: [model("tiny", 0.6), model("middle", 1.7), model("large", 4.6, false)] }).models;
  };
  expect(said("middle")).toEqual(["Fits here", "Recommended · Fits here", "Needs more machines"]);
  expect(said("tiny")).toEqual(["Fits here", "Fits here", "Needs more machines"]);
});

// All the host says once it has started again as the driver of the pool being made.
const made = (creating: Partial<NonNullable<SetupData["creating"]>>): SetupMaking => ({ stage: "creating", machine: { name: "mini" }, creating: { model: "a/small-Instruct", step: "starting", error: null, started_at: 0, ...creating } });

test("a pool whose making waits for memory says so, with the amount its owner may lower", () => {
  const held = made({ step: "measuring", error: { code: "held", for: "memory", error: "x" } });
  const aside = { "mini.cpu": { for_s: 60, back_after_s: 540, why: null, lacks_gib: 0.4 } };
  const html = page(held, { machine: "mini", at: 1_800_000_000, yielding: { held: true, for: "memory" }, yield: { memory: { keep_free_gib: null, keep_free_default_gib: 4, total_gib: 5.8, stepped_aside: aside } } });
  expect(html).toContain("0.4 GB of memory short");
  expect(html).not.toMatch(/\d\d:\d\d/); // and no time, with that missing
  expect(html).toContain("Downloading small<");
  expect(html.match(/<input[^>]*type="number"[^>]*>/)![0]).toContain('placeholder="4"');
  for (const nothing of [null, { machine: "mini" }, { machine: "mini", yield: { memory: null } }]) expect(page(held, nothing), JSON.stringify(nothing)).toMatch(/<input(?![^>]*placeholder)[^>]*type="number"/); // no amount to show, and still one to give
});

test("what has come of a download is said in MB below 1 GB, and the last step as one to come until it is reached", () => {
  const MB = 2 ** 20;
  expect([[0, 621], [40, 621], [621, 621], [40, 1740], [1024, 1740], [5000, 29000]].map(([done, total]) => downloadedOf(done * MB, total * MB))).toEqual(["0 / 621 MB", "40 / 621 MB", "621 / 621 MB", "40 MB / 1.7 GB", "1 / 1.7 GB", "4.9 / 28.3 GB"]);
  expect(page(made({ step: "downloading", done_bytes: 40 * MB, total_bytes: 621 * MB }))).toContain("First start: measure speed<");
  expect(page(made({ step: "measuring" }))).toContain("First start: measuring speed<");
});

test("one sent back for want of memory finds the model they asked for, what it lacks, and the list as it was", () => {
  const setup = small(4, { shortage: said(1.5, 2) });
  const two = { ...setup, models: [{ ...setup.models[0], name: "b/Two-7B", short: "Two-7B", needs_gib: 4, default: false, shortage: said(3, null) }, setup.models[0]] };
  const back = { ...two, creating: { model: "b/Two-7B", step: "starting", started_at: 0, error: { code: "does_not_fit", error: "x" } } } as SetupData;
  const names = (html: string) => [...html.matchAll(/name="model"[^>]*value="([^"]+)"/g)].map(([, v]) => v);
  expect(page(back).match(/<input[^>]*checked=""[^>]*>/)![0]).toContain("b/Two-7B");
  expect(names(page(back))).toEqual(names(page(two)));
  expect(names(page(two))).toEqual(["a/small", "b/Two-7B"]); // the family the host would take first
  expect(page({ ...back, creating: { ...back.creating!, model: "a/small" } })).toContain("1.5 GB of memory short");
});

test("a screen that cannot be drawn has something else in its place", () => {
  const one = new Boundary({ children: "the screen", instead: "something else" });
  expect(one.render()).toBe("the screen");
  one.state = Boundary.getDerivedStateFromError();
  expect(one.render()).toBe("something else");
});

test("while a pool is made, the step under way says for how long, and what it does where the host knows", () => {
  const making = (creating: Partial<NonNullable<SetupData["creating"]>>) =>
    page(made(creating))
      .match(/<li class="(on|stuck)">.*?<\/li>/)![0].replace(/<[^>]*>/g, "|").split("|").filter(Boolean).slice(1).join("");
  expect(making({ step_for_s: 12, doing: "building" })).toBe("Preparing the engine · 12 s so far");
  expect(making({ step: "measuring", step_for_s: 41, doing: "together" })).toBe("41 s so far · usually under a minute");
  expect(making({ step: "measuring", step_for_s: 95 })).toBe("1 min 35 s so far"); // a slow one: no longer said to be under a minute
  expect(making({ step: "downloading", done_bytes: 0, total_bytes: 2 ** 30, step_for_s: 1 })).toBe("0 MB / 1 GB"); // too soon to say how long
  expect(making({ step: "measuring", step_for_s: 41, error: { code: "held", for: "input", error: "x" } })).toBe("");
  expect(making({ step: "measuring" })).toBe(""); // an older host
});

test("the models stand in their families, first the one the host would take, then those this computer could hold, and each says about how much memory it takes", () => {
  const one = (name: string, needs_gib: number | null, more = {}) => ({ name, short: name.split("/")[1], size_gib: 1, needs_gib, fits_here: false, downloaded: false, default: false, ...more });
  const setup: SetupData = { ...small(2.5, {}), models: [one("Qwen/Qwen3.5-4B", 5), one("Qwen/Qwen2.5-14B-Instruct", 15.6), one("Qwen/Qwen4-35B-A3B", 20), one("Qwen/Qwen2.5-0.5B-Instruct", 1.2, { fits_here: true, default: true }), one("a/Other-7B", null)] };
  const html = page(setup);
  expect([...html.matchAll(/<h3[^>]*>(.*?)<\/h3>/g)].map(([, h]) => h)).toEqual(["Qwen2.5", "Qwen3.5", "Other", "Qwen4"]); // Qwen4 needs more than the 6 GB there are; what is not known may fit
  expect([...html.matchAll(/value="([^"]+)"/g)].map(([, v]) => v).filter((v) => v.includes("/"))).toEqual(["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen3.5-4B", "a/Other-7B", "Qwen/Qwen4-35B-A3B"]);
  expect([...html.matchAll(/<i class="fit-dot (\w+)"[^>]*><\/i>([^<]*)/g)].map(([, tone, says]) => [tone, says])).toEqual([["green", "About 1.2 GB of memory"], ["red", "About 15.6 GB of memory"], ["red", "About 5 GB of memory"], ["red", "About 20 GB of memory"]]);
});

test("where nothing fits, what to do about it stands before the models, and only there", () => {
  const before = (setup: SetupData) => page(setup).indexOf("Memory</h2>") < page(setup).indexOf("Model</h2>");
  expect(before(small(4, {}))).toBe(true);
  expect(before(small(2.5, { fits_here: true }))).toBe(false);
  expect(before(small(4, { needs_gib: null }))).toBe(false); // not known yet
});

test("the order once decided holds, whatever the host then says is free or would take", () => {
  const one = (name: string, needs_gib: number, more = {}) => ({ name, short: name, size_gib: 1, needs_gib, fits_here: false, downloaded: false, default: false, ...more });
  const setup: SetupData = { ...small(2.5, {}), models: [one("Qwen/Qwen3.5-4B", 5), one("Qwen/Qwen2.5-0.5B-Instruct", 1.2, { default: true, fits_here: true })] };
  const layout = setupLayout(setup)!;
  const later = [{ ...setup.models[0], default: true }, { ...setup.models[1], default: false }, one("b/New-1B", 1)];
  expect(setupGroups(later, layout).map((g) => g.label)).toEqual(["Qwen2.5", "Qwen3.5", "New"]);
  expect(setupLayout({ ...setup, models: setup.models.map((m) => ({ ...m, needs_gib: null })) })).toBeNull();
});

test("a model that fits is never marked as one that does not, however tight", () => {
  const html = page({ ...small(2.5, { fits_here: true }), memory: { ...small(2.5, {}).memory, lendable_now_gib: 2.5 } }); // it needs 2.5
  expect(html).toContain("fit-dot orange");
  expect(html).not.toContain("fit-dot red");
});

test("where keeping less would do it is the main button, and the first; trying again is that only where it would not", () => {
  const go = () => {}, keep = { gib: 1.7, typed: 1.7, effect: "slow" as const };
  const buttons = (lacking: Partial<Shortage>) => [...renderToStaticMarkup(createElement(ShortOfMemory, {
    lacking: { freeGib: 3.6, lacksGib: 2.3, keep: null, close: true, unfit: false, ...lacking }, busy: false, still: false, again: go, anyway: go, keepLess: go, no: go,
  })).matchAll(/<button([^>]*)>(?:<span>)?([^<]*)/g)].map(([, tag, words]) => (tag!.includes("primary") ? "* " : "") + words);
  expect(buttons({ keep })).toEqual(["* Keep only 1.7 GB for myself", "Try again", "Not now"]);
  expect(buttons({ keep, close: false })).toEqual(["* Keep only 1.7 GB for myself", "Not now"]);
  expect(buttons({ keep, starts: true })).toEqual(["* Keep only 1.7 GB for myself", "Create anyway", "Not now"]);
  expect(buttons({})).toEqual(["* Try again", "Not now"]);
});
