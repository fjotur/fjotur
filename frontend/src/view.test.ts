// The page's view of the host's reports.
import { describe, expect, it, test } from "vitest";
import type { Batch, Catalog, Pool, Status } from "./host";
import * as view from "./view";
import { RESOURCES, pickLanguage, plain, updateGuide } from "./i18n";

const G = 2 ** 30;
const NOW = 1000;
const status: Status = { at: NOW, machine: "mini", paused: false, yielding: { held: false }, lent: { "mini.gpu": { state: "running", memory_bytes: 48 * G } }, models: {}, disk_free_bytes: 1 };
const pool: Pool = {
  models: { m14: { devices: ["mini.gpu", "pc.card"], why_not: null, layers: [{ device: "mini.gpu", first: 1, last: 26 }, { device: "pc.card", first: 27, last: 48 }] } },
  machines: {
    pc: { reported_at: NOW - 5, paused: false, held: "Steam fills the screen", units: { "pc.card": { state: "running", memory_bytes: 10 * G } }, models: {} },
    old: { reported_at: NOW - 100, paused: false, held: null, units: { "old.gpu": { state: "running", memory_bytes: 10 * G } }, models: {} },
  },
};
const catalog: Catalog = { models: { m14: { layers: 48, whole: { size: 15 * G } }, m72: { layers: 80, whole: { size: 70 * G } } } };

describe("machines", () => {
  test("each gets the state that tells most: offline over paused over yielded over loaded", () => {
    const list = view.machines(status, pool, NOW);
    expect(list.map((m) => [m.name, m.state])).toEqual([["mini", "loaded"], ["pc", "yielded"], ["old", "offline"]]);
  });
  test("a model let go (cold) leaves its devices idle; loading or loaded they hold it; only a request under way is computing", () => {
    const withWarmth = (state: "cold" | "warming" | "warm", working = false) => ({ ...pool, models: { m14: { ...pool.models!.m14, warmth: { state }, working } } }) as Pool;
    const mini = (p: Pool) => view.machines(status, p, NOW).find((m) => m.name === "mini")?.state;
    expect(mini(withWarmth("cold"))).toBe("idle");
    expect(mini(withWarmth("warming"))).toBe("loaded");
    expect(mini(withWarmth("warm"))).toBe("loaded");
    expect(mini(withWarmth("warm", true))).toBe("computing");
  });
  test("the machines that keep models from running are those lending but paused, yielded or gone", () => {
    expect(view.holding(view.machines(status, pool, NOW))).toEqual(["pc", "old"]);
  });
});

describe("command jobs", () => {
  const cold = { ...pool, models: { m14: { ...pool.models!.m14, warmth: { state: "cold" as const } } } } as Pool;
  const withJobs = (jobs: { running: number; queued?: number; memory_bytes?: number } | undefined, p: Pool = cold) => {
    const s: Status = { ...status, lent: { ...status.lent, "mini.commands": { state: "running", does: "commands", memory_bytes: 21 * G, ...(jobs ? { jobs } : {}) } } };
    const mini = view.machines(s, p, NOW).find((m) => m.name === "mini")!;
    return { mini, rows: Object.fromEntries(mini.units.map((u) => [u.name, view.unitState(mini, u)])) };
  };
  test("a machine running a command job is not idle, and only the unit lent to them says so", () => {
    const { mini, rows } = withJobs({ running: 1, queued: 6, memory_bytes: 8.5 * G });
    expect(mini.state).toBe("jobs");
    expect(rows).toEqual({ "mini.gpu": "idle", "mini.commands": "jobs" });
    expect(mini.units.find((u) => u.commands)?.jobs).toEqual({ running: 1, queued: 6, usedBytes: 8.5 * G });
  });
  test("with none running, or a host that does not say, it stays as before", () => {
    expect(withJobs({ running: 0, queued: 6 }).mini.state).toBe("idle");
    expect(withJobs(undefined).mini.state).toBe("idle");
    expect(withJobs(undefined).mini.units.find((u) => u.commands)?.jobs).toBe(null);
  });
  test("a model answering comes first, and a model's unit keeps its own state", () => {
    const working = { ...pool, models: { m14: { ...pool.models!.m14, warmth: { state: "warm" as const }, working: true } } } as Pool;
    expect(withJobs({ running: 1 }, working).mini.state).toBe("computing");
    const warm = { ...pool, models: { m14: { ...pool.models!.m14, warmth: { state: "warm" as const } } } } as Pool;
    expect(withJobs({ running: 1 }, warm).rows).toEqual({ "mini.gpu": "loaded", "mini.commands": "jobs" });
  });
  test("on the driver its own report in the pool carries the jobs, when its status does not", () => {
    const s: Status = { ...status, lent: { ...status.lent, "mini.commands": { state: "running", does: "commands" } } };
    const p = { ...cold, machines: { ...cold.machines, mini: { reported_at: NOW, paused: false, held: null, models: {}, units: { "mini.commands": { state: "running", does: "commands", jobs: { running: 1, queued: 2, memory_bytes: 4 * G } } } } } } as Pool;
    const mini = view.machines(s, p, NOW).find((m) => m.name === "mini")!;
    expect(mini.state).toBe("jobs");
    expect(mini.units.find((u) => u.commands)?.jobs).toEqual({ running: 1, queued: 2, usedBytes: 4 * G });
  });
  test("on a machine with two units for models, only the one that holds layers is computing or loaded", () => {
    const two = (working: boolean): Pool => ({
      models: { m14: { devices: ["mini.gpu", "pc.card", "pc.cpu"], why_not: null, warmth: { state: "warm" }, working, layers: [{ device: "mini.gpu", first: 1, last: 26 }, { device: "pc.card", first: 27, last: 48 }] } },
      machines: { pc: { reported_at: NOW, paused: false, held: null, models: {}, units: { "pc.card": { state: "running" }, "pc.cpu": { state: "running" } } } },
    }) as Pool;
    const rows = (p: Pool) => {
      const pc = view.machines(status, p, NOW).find((m) => m.name === "pc")!;
      return [pc.state, ...pc.units.map((u) => view.unitState(pc, u))];
    };
    expect(rows(two(true))).toEqual(["computing", "computing", "idle"]);
    expect(rows(two(false))).toEqual(["loaded", "loaded", "idle"]);
  });
  test("paused or yielded says so on every row", () => {
    const s: Status = { ...status, paused: true, lent: { ...status.lent, "mini.commands": { state: "running", does: "commands", jobs: { running: 1 } } } };
    const mini = view.machines(s, cold, NOW).find((m) => m.name === "mini")!;
    expect(mini.units.map((u) => view.unitState(mini, u))).toEqual(["paused", "paused"]);
  });
});

test("a held machine carries the code of why, which the page translates", () => {
  const list = view.machines(status, { ...pool, machines: { ...pool.machines, pc: { ...pool.machines!.pc, held_for: "full_screen" } } }, NOW);
  expect(list.find((m) => m.name === "pc")?.heldFor).toBe("full_screen");
  expect(list.find((m) => m.name === "mini")?.heldFor).toBe(null);
});

test("a machine lent in by someone else is marked by the role the driver gave it", () => {
  const list = view.machines(status, { ...pool, machines: { ...pool.machines, pc: { ...pool.machines!.pc, role: "supplier" } } }, NOW);
  expect(list.find((m) => m.name === "pc")?.supplier).toBe(true);
  expect(list.filter((m) => m.name !== "pc").every((m) => !m.supplier)).toBe(true);
});

test("what this machine can lend: lent amounts found by either name, and room kept for the system except on a card", () => {
  const rows = view.lendRows({ ...status, lendable: {
    gpu: { kind: "mac", memory_total_bytes: 64 * G },
    card: { kind: "nvidia", memory_total_bytes: 12 * G },
  } });
  expect(rows).toEqual([
    { unit: "gpu", kind: "mac", model: null, maxGib: 56, lentGib: 48 },
    { unit: "card", kind: "nvidia", model: null, maxGib: 12, lentGib: 0 },
  ]);
  expect(view.lendRows({ ...status, lendable: undefined })).toEqual([]);
});

test("a loading device reads ready first, then its share of bytes, then nothing known", () => {
  expect(view.unitLoad({ done: null, total: null, ready: true })).toEqual({ ready: true });
  expect(view.unitLoad({ done: 5, total: 10, ready: true })).toEqual({ ready: true });
  expect(view.unitLoad({ done: 5, total: 10, ready: false })).toEqual({ ready: false, pct: 50 });
  expect(view.unitLoad({ done: 5, total: 10 })).toEqual({ ready: false, pct: 50 }); // a host from before ready was told
  expect(view.unitLoad({ done: null, total: null, ready: false })).toEqual({ ready: false, pct: null });
});

test("the lengths a model may be served for are listed shortest first, with what each keeps or lacks", () => {
  const placed = { ...pool, models: { ...pool.models, m14: { ...(pool.models?.m14 || {}), context: 32768, kept: 3, contexts: {
    "131072": { fits: false as const, why: "no room", missing: { lend_more: { "mini.gpu": 3 * G } } },
    "8192": { fits: true as const, seats: 6, kept: 4 },
    "65536": { fits: false as const, why: "holds 32768 positions", file_positions: 32768 },
  } } } };
  const m = view.models(catalog, view.machines(status, placed, NOW), placed).find((x) => x.name === "m14")!;
  expect(m.context).toBe(32768);
  expect(m.kept).toBe(3);
  expect(m.contexts.map((c) => [c.tokens, c.fits, c.seats, c.why])).toEqual([[8192, true, 6, null], [65536, false, null, "holds 32768 positions"], [131072, false, null, "no room"]]);
  expect(m.contexts.map((c) => c.kept)).toEqual([4, null, null]);
  expect(m.contexts[1].fileMost).toBe(32768);
  expect(m.contexts[2].short?.bytes).toBeGreaterThanOrEqual(3 * G);
  expect([8192, 131072, 3000].map(view.contextLabel)).toEqual(["8K", "128K", "3000"]);
});

test("what a model keeps of its conversations is said when it keeps none too, and not where the pool does not say", () => {
  expect(view.keptLine(null)).toBe(null);
  expect(view.keptLine(0)).toEqual({ key: "m.keptNone" });
  expect(view.keptLine(2)).toEqual({ key: "m.kept", vars: { count: 2 } });
});

test("keeping none is told apart from not being told, for the model served and for each length that fits", () => {
  const placed = { ...pool, models: { ...pool.models, m14: { ...(pool.models?.m14 || {}), context: 32768, kept: 0, contexts: {
    "8192": { fits: true as const, seats: 6, kept: 2 },
    "32768": { fits: true as const, seats: 1, kept: 0 },
    "65536": { fits: true as const, seats: 1 },
    "131072": { fits: false as const, why: "no room", kept: 0 },
  } } } };
  const m = view.models(catalog, view.machines(status, placed, NOW), placed).find((x) => x.name === "m14")!;
  expect(m.kept).toBe(0);
  expect(m.contexts.map((c) => c.kept)).toEqual([2, 0, null, null]);
});

test("a model this machine's app has other files for is told apart; another machine's is that machine's to say", () => {
  const differs = { pool: { state: "different" as const, error: "upgrade the app here" } };
  const of = (s: Status, p: Pool) => view.models(catalog, view.machines(s, p, NOW), p).find((x) => x.name === "m72")!.different;
  expect(of({ ...status, models: { m72: differs } }, pool)).toBe(true);
  expect(of(status, { ...pool, machines: { pc: { ...pool.machines!.pc, models: { m72: differs } } } } as Pool)).toBe(false);
  expect(of(status, pool)).toBe(false);
});

test("the pool's model that nothing holds says so, unless how much memory is missing says it better", () => {
  const of = (whyNot: string | null, short: view.ModelView["short"] = null, running = false) => view.unplacedLine({ whyNot, short, running });
  expect(of("no device has come yet")).toEqual({ key: "m.waitingDevices", words: null });
  expect(of("cannot begin on any of these devices")).toEqual({ key: "serve.why.cannot", words: "cannot begin on any of these devices" });
  expect(of("does not fit", { machine: "mini", bytes: G })).toBeNull();
  expect(of(null)).toBeNull();
  expect(of("x", null, true)).toBeNull();
});

describe("summary", () => {
  test("counts only machines online and names the largest model that fits", () => {
    const list = view.machines(status, pool, NOW);
    const s = view.summary(list, view.models(catalog, list, pool));
    expect(s.lentBytes).toBe(58 * G);
    expect(s.largest).toBe("m14"); // 58 GB holds the 15 GB model, not the 70 GB one
    expect(s.online).toBe(2);
    expect(s.devices).toBe(3); // one row each for mini.gpu, pc.card and old.gpu
    const twoUnits: Status = { ...status, lent: { ...status.lent, "mini.cpu": { state: "running", memory_bytes: 8 * G } } };
    const both = view.machines(twoUnits, pool, NOW);
    expect(view.summary(both, view.models(catalog, both, pool)).devices).toBe(4); // a card and a processor are two devices
    const lendsNothing: Status = { ...status, lent: {} };
    const none = view.machines(lendsNothing, pool, NOW);
    expect(view.summary(none, view.models(catalog, none, pool)).devices).toBe(3); // a machine lending nothing is still one row
    const largest = (gib: number) => {
      const more = view.machines({ ...status, lent: { "mini.gpu": { state: "running", memory_bytes: gib * G } } }, pool, NOW);
      return view.summary(more, view.models(catalog, more, pool)).largest;
    };
    expect(largest(64)).toBe("m14"); // with the PC's 10, the 70 GB model would leave less than a tenth of 74: the host turns it down
    expect(largest(68)).toBe("m72");
  });

  test("says nothing it does not know when memory is not reported", () => {
    const bare: Status = { ...status, lent: { "mini.gpu": { state: "running" } } };
    const list = view.machines(bare, null, NOW);
    expect(view.summary(list, view.models(catalog, list, null)).lentBytes).toBeNull();
  });
});

test("a device's cells are lit where it holds layers of the running model", () => {
  const cells = view.layerCells(48, pool.models!.m14.layers!, "pc.card");
  expect(cells.filter(Boolean).length).toBe(22);
  expect(cells[26]).toBe(true);
  expect(cells[25]).toBe(false);
});

test("a model on a machine is as far along as its least ready role", () => {
  const s = view.modelState({ whole: { state: "ready", done_bytes: 10, total_bytes: 10 }, front: { state: "downloading", done_bytes: 5, total_bytes: 10 } });
  expect(s.state).toBe("downloading");
  expect(s.pct).toBe(75);
  expect(view.modelState({ whole: { state: "failed", no_room: true, done_bytes: 2, total_bytes: 10 } }).missingBytes).toBe(8);
});

test("a reply's note says greedy decoding and who held the devices", () => {
  expect(view.replyNote({ sampling: { temperature_asked: 0.7, temperature_used: 0 } }).greedy).toBe(true);
  expect(view.replyNote({}).greedy).toBe(false);
  expect(view.replyNote({ interrupted: { held: { mini: "the owner paused it" } } }).interrupted).toEqual({ kind: "held", machines: [{ machine: "mini", why: "the owner paused it" }] });
  expect(view.replyNote({ interrupted: { held: {} } }).interrupted?.kind).toBe("offline");
  expect(view.replyNote({ interrupted: { held: {}, no_room: { positions: 4096, read: 2048 } } }).interrupted).toEqual({ kind: "noRoom", machines: [], read: 2048 });
});

describe("languages", () => {
  test("every language has every word English has, with the same placeholders", () => {
    const english = RESOURCES.en as Record<string, string>;
    const holes = (s: string) => (s.match(/\{\{\w+\}\}/g) || []).sort().join();
    for (const [lang, words] of Object.entries(RESOURCES) as [string, Record<string, string>][]) {
      expect(Object.keys(english).filter((k) => !(k in words)), lang).toEqual([]);
      for (const k of Object.keys(english)) expect(holes(words[k]), `${lang} ${k}`).toBe(holes(english[k]));
    }
  });

  test("the words that say a version differs mark which of them are the link, in every language", () => {
    for (const [lang, words] of Object.entries(RESOURCES) as [string, Record<string, string>][])
      for (const k of ["m.different", "otherVersions"]) expect(words[k], `${lang} ${k}`).toMatch(/<update>[^<]+<\/update>/);
    expect(plain(RESOURCES.en["m.different"])).toBe("Different version; update first");
  });

  test("how to update is read in Chinese from the Chinese README, and else from the English one", () => {
    for (const lang of ["zh-Hant", "zh-Hans"]) expect(decodeURIComponent(updateGuide(lang))).toMatch(/\/README\.zh-TW\.md#更新$/);
    for (const lang of ["en", "ja"]) expect(updateGuide(lang)).toMatch(/\/README\.md#updating$/);
  });

  test("the first language follows the browser, and a saved choice wins", () => {
    expect(pickLanguage(null, "zh-TW")).toBe("zh-Hant");
    expect(pickLanguage(null, "zh-CN")).toBe("zh-Hans");
    expect(pickLanguage(null, "ja-JP")).toBe("ja");
    expect(pickLanguage(null, "fr")).toBe("en");
    expect(pickLanguage("ja", "zh-TW")).toBe("ja");
  });
});

test("warmth: progress over the devices that report, eta and cooling time", () => {
  expect(view.warmthView(undefined, 0)).toBeNull();
  const w = view.warmthView({ state: "warming", devices: { "a.gpu": { done: 18, total: 28 }, "b.cpu": { done: null, total: null }, "c.card": { done: 10, total: 20 } }, eta_s: 4.2 }, 0)!;
  expect(w.progress).toBe(58); // (18 + 10) / (28 + 20)
  expect(w.etaS).toBe(4.2);
  expect(view.warmthView({ state: "warming", devices: { "b.cpu": { done: null, total: null } } }, 0)!.progress).toBeNull();
  expect(view.warmthView({ state: "cooling", cold_at: 400 }, 100)!.coldInS).toBe(300);
  expect(view.warmthView({ state: "warm" }, 100)!.coldInS).toBeNull();
});

describe("asking about usage statistics", () => {
  test.each([
    [null, false],
    [{ version: 1, choice: "unasked", chosen_version: null }, true],
    [{ version: 1, choice: "no", chosen_version: 1 }, false],
    [{ version: 1, choice: "share", chosen_version: 1 }, false],
    [{ version: 2, choice: "share", chosen_version: 1 }, true],
    [{ version: 2, choice: "no", chosen_version: 1 }, true],
  ])("%j asks: %s", (usage, asks) => {
    expect(view.asksUsage(usage)).toBe(asks);
  });
});

describe("the record", () => {
  const record = {
    since: 100,
    level: { level: 8, reached: 13, from: 12, next: 14 },
    kinds: { mac: 2 },
    badges: [{ id: "three" as const, at: 300 }, { id: "combined" as const, at: 200 }],
    events: [
      { at: 100, code: "installed" as const },
      { at: 100, code: "machine_joined" as const, kind: "mac" as const },
      { at: 300, code: "badge" as const, badge: "three" as const },
    ],
    tokens_written: 0,
  };
  test("every badge in its order, earned ones with their time", () => {
    expect(view.recordView(record).badges).toEqual([
      { id: "combined", at: 200 }, { id: "three", at: 300 }, { id: "mac_nvidia", at: null }, { id: "big_model", at: null }, { id: "million", at: null },
    ]);
  });
  test("the way to the next level, and the top", () => {
    const v = view.recordView(record);
    expect([v.level, v.toNext, v.progress]).toEqual([8, 1, 0.5]);
    const top = view.recordView({ ...record, level: { level: 10, reached: 17, from: 17, next: null } });
    expect([top.toNext, top.progress]).toEqual([null, 1]);
  });
  test("the timeline is newest first", () => {
    expect(view.recordView(record).events.map((e) => e.code)).toEqual(["badge", "machine_joined", "installed"]);
  });
});

describe("Wi-Fi in a running line", () => {
  const m = (name: string, unit: string, kind?: "wired" | "wifi") =>
    ({ name, units: [{ name: unit, state: "running", waitingFor: null, lentBytes: 1 }], network: kind ? { kind } : null }) as unknown as view.MachineView;
  const running = (devices: string[]) => ({ devices }) as unknown as view.ModelView;
  test("names the machines on Wi-Fi that a model is spread over", () => {
    expect(view.wifiInLine([m("mini", "mini.cpu", "wired"), m("pc", "pc.card", "wifi"), m("mbp", "mbp.gpu", "wifi")], running(["mini.cpu", "pc.card"]))).toEqual(["pc"]);
  });
  test("says nothing for a model on one machine, or none running", () => {
    expect(view.wifiInLine([m("pc", "pc.card", "wifi"), m("mini", "mini.cpu", "wifi")], running(["pc.card"]))).toEqual([]);
    expect(view.wifiInLine([m("pc", "pc.card", "wifi")], null)).toEqual([]);
  });
});

describe("a reply's thinking and answer", () => {
  test("no thinking: all of it is the answer", () => {
    expect(view.replyParts("", "Hi there")).toEqual({ thinking: null, answer: "Hi there", answering: true });
  });
  test("thinking sent apart, the answer not begun yet", () => {
    expect(view.replyParts("let me see", "")).toEqual({ thinking: "let me see", answer: "", answering: false });
  });
  test("thinking in tags, still open, and while the tag itself is half written", () => {
    expect(view.replyParts("", "<think>\nlet me")).toEqual({ thinking: "let me", answer: "", answering: false });
    expect(view.replyParts("", "<thi")).toEqual({ thinking: "", answer: "", answering: false });
  });
  test("thinking in tags, closed, then the answer", () => {
    expect(view.replyParts("", "<think>\nhm\n</think>\n\nBlue.")).toEqual({ thinking: "hm", answer: "Blue.", answering: true });
  });
  test("a template that opened the tag itself: only the closing tag is written", () => {
    expect(view.replyParts("", "hm\n</think>\n\nBlue.")).toEqual({ thinking: "hm", answer: "Blue.", answering: true });
  });
  test("a text that only mentions a tag later is not thinking", () => {
    expect(view.replyParts("", "Use <think> tags")).toEqual({ thinking: null, answer: "Use <think> tags", answering: true });
  });
});

describe("batches", () => {
  const base = {
    id: "batch_1", model: "m", instruction: "從合約裡找出甲方、乙方、總金額(新台幣)和到期日。日期寫成 2026-12-31。", shape: { kind: "fields" as const, names: ["甲方", "到期日"] },
    source: "web" as const, trial: false, created_at: 0, state: "running" as const,
    counts: { total: 10, done: 4, failed: 1, waiting: 3, running: 1, unreadable: 1, too_long: 0 },
  };
  test("a machine taken back is named; the others are the machines that finished pieces lately", () => {
    const v = view.batchView({ ...base, held: { pc: "taken back by its owner" }, machines: ["mini.gpu", "pc.card", "mini.cpu"], eta_s: 290 });
    expect(v.held).toEqual(["pc"]);
    expect(v.others).toEqual(["mini"]);
    expect(v.etaMinutes).toBe(5);
    expect(v.unusable).toBe(1);
    expect(v.active).toBe(true);
    expect(v.title.endsWith("…")).toBe(true);
  });
  test("when nothing can go on, it says who it waits for and gives no time", () => {
    const v = view.batchView({ ...base, state: "waiting_for", waiting_for: { pc: "taken back" }, eta_s: 100 });
    expect(v.waitingFor).toEqual(["pc"]);
    expect(v.etaMinutes).toBeNull();
  });
  test("the newer host says why it waits as a reason; the older one named machines", () => {
    const v = view.batchView({ ...base, state: "waiting_for", waiting_for: { reason: "capacity", what: null } });
    expect(v.waitReason).toEqual({ reason: "capacity", what: null });
    expect(v.waitingFor).toEqual([]);
  });
  test("an empty field is counted, not failed", () => {
    const pieces = [
      { n: 0, place: "a.pdf", state: "done" as const, value: { 甲方: "王", 到期日: null } },
      { n: 1, place: "b.pdf", state: "done" as const, value: { 甲方: "林", 到期日: "2026-01-01" } },
      { n: 2, place: "c.pdf", state: "failed" as const, value: null },
    ];
    expect(view.emptyFields(base.shape, pieces)).toEqual([["到期日", 1]]);
    expect(view.emptyFields({ kind: "text" }, pieces)).toEqual([]);
  });
  test("tonight at 11 is today's if it has not passed, tomorrow's if it has", () => {
    const at = (h: number) => { const d = new Date(2026, 11, 4, h, 0, 0); return d.getTime() / 1000; };
    expect(view.nextAt(at(18), 23)).toBe(at(23));
    expect(view.nextAt(at(23) + 60, 23)).toBe(at(23) + 86400);
  });
  test("a size in MB below a gigabyte", () => {
    expect(view.size(5 * 2 ** 20)).toBe("5 MB");
    expect(view.size(3 * 2 ** 30)).toBe("3.0 GB");
    expect(view.size(24)).toBe("24 B");
    expect(view.size(300 * 1024)).toBe("300 KB");
  });
});

describe("why a piece failed", () => {
  test("the host's code picks the page's words; an unknown code has none", () => {
    expect(view.reasonKey("no_field")).toBe("batch.why.noField");
    expect(view.reasonKey("wrong_fields")).toBe("batch.why.shape");
    expect(view.reasonKey("cut_off")).toBe("batch.why.cutOff");
    expect(view.reasonKey("thought_out")).toBe("batch.why.thoughtOut");
    expect(view.reasonKey("something_new")).toBeNull();
    expect(view.reasonKey(null)).toBeNull();
  });
});

describe("command batches", () => {
  const cmd = { id: "run-1", kind: "command", state: "done", created_at: 0, counts: { total: 4, waiting: 0, running: 0, done: 4, failed: 0, cancelled: 0 },
    plan: { command: ["study-count", "{each}", "{out:result}"], platforms: ["macos-arm64"] }, waiting_for: [] } as unknown as Batch;
  test("are told apart from batches of asks, and their plan is the command", () => {
    expect(view.isCommand(cmd)).toBe(true);
    expect(view.planId(cmd)).toBeNull();
    expect(view.commandText(view.commandPlan(cmd)!)).toBe("study-count {each} {out:result}");
    expect(view.batchView(cmd).done).toBe(4);
  });
  test("a code a command ended with reads in the page's words", () => {
    expect(view.reasonKey("exit")).toBe("batch.why.exit");
    expect(view.reasonKey("input_mismatch")).toBe("batch.why.inputChanged");
  });
});

describe("a model that does not fit", () => {
  test("says the machine with the least to add, rounded up to half a GB, or else one more machine", () => {
    expect(view.shortOf({ lend_more: { "mbp.cpu": 0.69 * G, "pc.cpu": 3.2 * G }, another_machine: 1.0 * G })).toEqual({ machine: "mbp", bytes: 1 * G });
    expect(view.shortOf({ lend_more: {}, another_machine: 1.01 * G })).toEqual({ machine: null, bytes: 1.5 * G });
    expect(view.shortOf({ lend_more: { "mbp.cpu": 64 * 2 ** 20 } })).toEqual({ machine: "mbp", bytes: 0.5 * G });
    // What the host worked out for the 3-bit Qwen4 on a Mac lending 10 GiB and a 12 GB card, 2026-12-07.
    expect(view.shortOf({ lend_more: { "t.mac": 469762048 }, another_machine: 469762048 })).toEqual({ machine: "t", bytes: 0.5 * G });
    expect(view.shortOf({ lend_more: { "t.mac": 1275068416 }, another_machine: 1409286144 })).toEqual({ machine: "t", bytes: 1.5 * G });
    expect(view.shortOf(undefined)).toBeNull();
  });
  test("a running model has no shortfall, whatever the host still says", () => {
    const p = { ...pool, models: { m14: { ...pool.models!.m14, missing: { another_machine: G } } } } as Pool;
    expect(view.models(catalog, view.machines(status, p, NOW), p).find((m) => m.name === "m14")?.short).toBeNull();
  });

  test("while a first start measures, what the last front said of the model is not shown as now", () => {
    const old = { ...pool.models!.m14, why_not: "does not fit", missing: { lend_more: { "pc.cpu": 3.87 * G } } };
    const p = { ...pool, models: { m14: { ...old, measuring: { since: NOW - 60, step: "together", eta_s: 290 } } } } as Pool;
    const m = view.models(catalog, view.machines(status, p, NOW), p).find((x) => x.name === "m14")!;
    expect(m.measuring).toEqual({ etaS: 290 });
    expect([m.running, m.short, m.whyNot]).toEqual([false, null, null]);
    const q = { ...pool, models: { m14: { ...old, measuring: { since: NOW, step: "layers" } } } } as Pool;
    expect(view.models(catalog, view.machines(status, q, NOW), q).find((x) => x.name === "m14")!.measuring).toEqual({ etaS: null });
  });
});

describe("versions", () => {
  test("machines on another version than the driver, and those too old to say", () => {
    const pool = { version: "1.6.0", machines: { mini: { version: "1.6.0" }, pc: { version: "1.5.0" }, old: {} } } as Pool;
    expect(view.otherVersions(pool)).toEqual([{ name: "old", version: null }, { name: "pc", version: "1.5.0" }]);
  });
  test("nothing when the driver does not say its own", () => {
    expect(view.otherVersions({ machines: { pc: { version: "1.5.0" } } } as Pool)).toEqual([]);
    expect(view.otherVersions(null)).toEqual([]);
  });
});

describe("hardware and given names", () => {
  it("writes a card or processor the short way", () => {
    expect(view.shortModel("NVIDIA GeForce RTX 4070 Ti")).toBe("RTX 4070 Ti");
    expect(view.shortModel("Apple M4 Pro")).toBe("M4 Pro");
    expect(view.shortModel("12th Gen Intel(R) Core(TM) i7-12700K")).toBe("Intel Core i7-12700K");
    expect(view.shortModel("AMD Ryzen 9 7950X 16-Core Processor")).toBe("AMD Ryzen 9 7950X");
    expect(view.shortModel("Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz")).toBe("Intel Xeon Gold 6338");
    expect(view.shortModel(undefined)).toBeNull();
  });

  it("numbers two of the same on one machine, and falls back to the kind", () => {
    const u = (name: string, hardware: string | null, kind: string | null = "nvidia", commands = false) => ({ name, kind, hardware, commands, state: "running", waitingFor: null, lentBytes: null, jobs: null, computing: false, loaded: false });
    expect(view.unitLabels([u("pc.card0", "RTX 3060"), u("pc.card1", "RTX 3060"), u("pc.cpu", "Ryzen 9", "cpu")], (k) => k)).toEqual(["RTX 3060 #1", "RTX 3060 #2", "Ryzen 9"]);
    expect(view.unitLabels([u("pc.card", null)], (k) => `kind:${k}`)).toEqual(["kind:nvidia"]);
  });

  it("calls a unit lent to command jobs by that use, not a second processor", () => {
    const u = (name: string, commands: boolean) => ({ name, kind: "cpu", hardware: "Intel Core i7-12700K", commands, state: "running", waitingFor: null, lentBytes: null, jobs: null, computing: false, loaded: false });
    expect(view.unitLabels([u("pc.cpu", false), u("pc.programs", true)], (k) => `kind:${k}`)).toEqual(["Intel Core i7-12700K", "kind:commands"]);
  });

  it("counts only what models can use toward a machine's lending", () => {
    const pool = { driver: "mini", machines: { pc: { reported_at: 100, units: {
      "pc.cpu": { state: "running", kind: "cpu", does: "model", memory_bytes: 16 * 2 ** 30 },
      "pc.programs": { state: "running", kind: "cpu", does: "commands", memory_bytes: 19 * 2 ** 30 } } } } } as unknown as Pool;
    const pc = view.machines(null, pool, 100).find((m) => m.name === "pc");
    expect(pc?.lentBytes).toBe(16 * 2 ** 30);
  });

  it("shows a machine by the name given to it, and its units by their hardware", () => {
    const pool = { driver: "mini", machines: { pc: { display_name: "客廳的 PC", reported_at: 100, units: { "pc.card": { state: "running", kind: "nvidia", model: "NVIDIA GeForce RTX 4090" } } } } } as unknown as Pool;
    const status = { at: 100, machine: "mini", lent: { "mini.cpu": { state: "running" } }, lendable: { cpu: { kind: "mac", model: "Apple M4", memory_total_bytes: 1 } } } as unknown as Status;
    const list = view.machines(status, pool, 100);
    expect(list.map((m) => m.label)).toEqual(["mini", "客廳的 PC"]);
    expect(list[0].units[0].hardware).toBe("M4");
    expect(list[1].units[0].hardware).toBe("RTX 4090");
  });

  it("shows a name just confirmed before the pool's copy has it, and the pool's again after a while", () => {
    const pool = { driver: "mini", machines: { mbp: { display_name: "舊名字", reported_at: 100 }, pc: { reported_at: 100 } } } as unknown as Pool;
    const list = view.machines(null, pool, 100);
    const given = { mbp: { name: "書房的筆電", at: 100 }, pc: { name: null, at: 100 } };
    expect(view.withGivenNames(list, given, 110).map((m) => m.label)).toEqual(["書房的筆電", "pc"]);
    expect(view.withGivenNames(list, { mbp: { name: null, at: 100 } }, 110).map((m) => m.label)).toEqual(["mbp", "pc"]);
    expect(view.withGivenNames(list, given, 100 + view.GIVEN_NAME_HOLD_S + 1).map((m) => m.label)).toEqual(["舊名字", "pc"]);
  });
});

describe("making a pool from the page", () => {
  const memory = { keep_free_default_gib: 4, keep_free_gib: null, lend_at_most_gib: null, lendable_now_gib: 3.2, cards_gib: null };

  it("moves what can be lent by what the owner keeps instead", () => {
    expect(view.setupLendable(memory, null)).toBe(3.2);
    expect(view.setupLendable(memory, 2)).toBe(5.2);
    expect(view.setupLendable(memory, 10)).toBe(0);
    expect(view.setupLendable({ ...memory, keep_free_gib: 6 }, 4)).toBe(5.2);
    expect(view.setupLendable({ ...memory, lend_at_most_gib: 4 }, 1)).toBe(4);
    // A card lends on top of the processor's share, whatever the owner keeps and whatever caps the processor.
    expect(view.setupLendable({ ...memory, cards_gib: 11 }, 10)).toBe(11);
    expect(view.setupLendable({ ...memory, cards_gib: 11, lend_at_most_gib: 1 }, null)).toBe(12);
  });

  it("calls a restart lost only after half a minute without an answer", () => {
    expect(view.setupLost(true, 100, 120)).toBe(false);
    expect(view.setupLost(true, 100, 131)).toBe(true);
    expect(view.setupLost(false, 100, 500)).toBe(false);
  });
});

describe("a model's layers as runs", () => {
  test("each unit's run in order, and the layers not placed yet as their own", () => {
    expect(view.layerRuns(6, [{ device: "mac", first: 1, last: 3 }, { device: "pc", first: 4, last: 5 }])).toEqual([
      { device: "mac", first: 1, last: 3 }, { device: "pc", first: 4, last: 5 }, { device: null, first: 6, last: 6 },
    ]);
  });
});

describe("light or dark", async () => {
  const theme = await import("./theme");
  test("goes round the system's, light and dark, and keeps only a choice", () => {
    const kept = new Map<string, string>();
    const store = { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v), removeItem: (k: string) => void kept.delete(k) };
    expect(theme.savedTheme(store)).toBe("system");
    theme.keepTheme(store, theme.nextTheme("system"));
    expect(theme.savedTheme(store)).toBe("light");
    theme.keepTheme(store, theme.nextTheme("light"));
    expect(theme.savedTheme(store)).toBe("dark");
    theme.keepTheme(store, theme.nextTheme("dark"));
    expect(theme.savedTheme(store)).toBe("system");
    expect(kept.size).toBe(0);
  });
});

describe("downloadPace", () => {
  it("says nothing until two readings are a few seconds apart", () => {
    expect(view.downloadPace([], 100)).toBeNull();
    expect(view.downloadPace([{ at: 0, done: 0 }], 100)).toBeNull();
    expect(view.downloadPace([{ at: 0, done: 0 }, { at: 1, done: 10 }], 100)).toBeNull();
  });
  it("takes the pace over the last window and the rest at that pace", () => {
    const pace = view.downloadPace([{ at: 0, done: 0 }, { at: 25, done: 999 }, { at: 40, done: 1000 }, { at: 50, done: 2000 }], 12000);
    expect(pace).toEqual({ perSecond: 100, leftS: 100 });
  });
  it("says nothing while it stands still", () => {
    expect(view.downloadPace([{ at: 0, done: 50 }, { at: 10, done: 50 }], 100)).toBeNull();
  });
  it("is read in MB/s, or GB/s when that fast", () => {
    expect(view.rate(12.4e6)).toBe("12 MB/s");
    expect(view.rate(200e3)).toBe("1 MB/s");
    expect(view.rate(1.25e9)).toBe("1.3 GB/s");
  });
  it("keeps a download's bytes over its roles", () => {
    const m = view.modelState({ a: { state: "downloading", done_bytes: 10, total_bytes: 40 }, b: { state: "ready", done_bytes: 30, total_bytes: 30 } } as never);
    expect([m.doneBytes, m.totalBytes, m.pct]).toEqual([40, 70, 57]);
  });
});

describe("what a model's need is weighed against", () => {
  const list = view.machines(status, pool, NOW);
  test("what the pool lends, where the pool says who is in it", () => {
    expect(view.lentByPool(pool, list)).toBe(view.lendingNow(list));
  });
  test("nothing while the front starts or measures, off the pool, or from a copy gone old: this machine alone is no pool", () => {
    expect(view.lentByPool(null, list)).toBe(null);
    expect(view.lentByPool({ models: pool.models }, list)).toBe(null);
    expect(view.lentByPool({ ...pool, stale: true }, list)).toBe(null);
    expect(view.memoryFit({ size: 40 * G, fits: null, shortfall: null, placedBytes: null }, null)).toMatchObject({ share: null, tone: "none" });
  });
  test("a unit the host gave up on is not idle", () => {
    const gone = { ...status, lent: { "mini.gpu": { state: "gave up", memory_bytes: 48 * G } } } as Status;
    expect(view.machines(gone, null, NOW)[0].state).toBe("stalled");
  });
});

test("Enter that takes an input method's words is not the field's own", () => {
  expect([{ isComposing: true, keyCode: 13 }, { isComposing: false, keyCode: 229 }, { isComposing: false, keyCode: 13 }].map(view.composing)).toEqual([true, true, false]);
});

describe("switching the model the pool runs", () => {
  const of = (state: "loading" | "served" | "went_back") =>
    view.models(catalog, view.machines(status, pool, NOW), pool, { to: "m72", from: "m14", state, at: NOW, why: state === "went_back" ? "does not fit" : null });
  test("only the model switched to says so, and nothing once it is served", () => {
    expect(of("loading").map((m) => m.switching)).toEqual([null, { state: "loading" }]);
    expect(of("went_back").map((m) => m.switching)).toEqual([null, { state: "went_back", to: "m14", reason: { kind: "words", words: "does not fit" } }]);
    expect(of("served").map((m) => m.switching)).toEqual([null, null]);
  });
  test("why it went back: what one device would have to lend, one more machine, a kind the page has words for, or the front's own words", () => {
    const list = view.machines({ ...status, lent: { ...status.lent, "mini.cpu": { state: "running", memory_bytes: 8 * G }, "mini.commands": { state: "running", does: "commands", memory_bytes: G } } }, pool, NOW);
    const of = (more: object) => view.wentBackReason({ to: "m72", from: "m14", state: "went_back", at: NOW, why: "said in English", ...more }, list);
    expect(of({ missing: { lend_more: { "pc.card": 1.2 * G, "mini.gpu": 3 * G }, another_machine: 2 * G }, code: "no_room" })).toEqual({ kind: "lend", machine: "pc", unit: null, bytes: 1.5 * G });
    expect(of({ missing: { lend_more: { "mini.cpu": G } } })).toEqual({ kind: "lend", machine: "mini", unit: "mini.cpu", bytes: G });
    expect(of({ missing: { lend_more: { "mini.cpu": G } }, code: null })).toMatchObject({ kind: "lend" }); // with no word of one more machine
    expect(of({ missing: { lend_more: {}, another_machine: 2 * G } })).toEqual({ kind: "machine", bytes: 2 * G });
    expect(of({ missing: null, code: "timeout" })).toEqual({ kind: "code", code: "timeout", words: null });
    expect(of({ missing: null, code: "cannot" })).toEqual({ kind: "code", code: "cannot", words: "said in English" });
    expect(of({ missing: null, code: "something new" })).toEqual({ kind: "words", words: "said in English" });
    expect(of({})).toEqual({ kind: "words", words: "said in English" });
    expect(of({ why: null })).toBeNull();
    for (const words of Object.values(RESOURCES) as Record<string, string>[]) for (const c of view.WENT_BACK_CODES) expect(words[`serve.why.${c}`]).toBeTruthy();
  });
  test("a model gone back from for want of memory does not fit, and no need is worked out from what was lent then", () => {
    const list = view.machines(status, pool, NOW);
    const fit = (more: object) => { const m = view.models(catalog, list, pool, { to: "m72", from: "m14", state: "went_back", at: NOW, why: "x", ...more }).find((x) => x.name === "m72")!; return [m.fits, m.shortfall]; };
    expect(fit({ code: "no_room", missing: { lend_more: { "pc.card": 1.2 * G } } })).toEqual([false, null]);
    expect(fit({ code: "timeout", missing: null })).toEqual([null, null]);
  });
  test("the one model served is not offered again, laid out or not; one of two served is", () => {
    const short = { models: { m14: { why_not: "does not fit" } }, machines: {} } as Pool;
    const two = { models: { m14: { why_not: "does not fit" }, m72: {} }, machines: {} } as Pool;
    expect(view.models(catalog, [], short).map((m) => m.onlyServed)).toEqual([true, false]);
    expect(view.models(catalog, [], two).map((m) => m.onlyServed)).toEqual([false, false]);
  });
  test("a refusal says what to do; one any change may meet is left to the page", () => {
    expect(view.serveRefused("does_not_fit", { short_gib: 12 }, "google/gemma-4-31B-it")?.vars?.more).toBe("12 GB");
    expect(view.serveRefused("busy", {}, "m72")?.key).toBe("serve.busy");
    expect(view.serveRefused("not_downloaded", {}, "m72")?.key).toBe("serve.notDownloaded");
    expect(view.serveRefused("not_driver", {}, "m72")).toBeNull();
  });
});

// The catalog fjotur ships, by name and size.
const SHIPPED: { name: string; size: number }[] = [
  ["Qwen/Qwen2.5-0.5B-Instruct", 0.6], ["Qwen/Qwen2.5-1.5B-Instruct", 1.7], ["Qwen/Qwen2.5-14B-Instruct", 13.8],
  ["Qwen/Qwen2.5-32B-Instruct", 30.6], ["Qwen/Qwen3.5-4B", 4.5], ["Qwen/Qwen3.6-35B-A3B", 20.5], ["Qwen/Qwen3.8-27B", 19.2],
  ["Qwen/Qwen4-35B-A3B", 28.3], ["Qwen/Qwen4-35B-A3B-4bit", 35.5], ["ornith-ai/Ornith-1.5-35B-A3B", 20.8],
].map(([name, gb]) => ({ name: name as string, size: (gb as number) * G }));
const names = (groups: view.ModelGroup<{ name: string }>[]) => groups.map((g) => [g.label, g.models.map((m) => view.shortName(m.name))]);

describe("model families", () => {
  test("a family is the name and version a model is one size of", () => {
    expect(SHIPPED.map((m) => view.familyOf(m.name))).toEqual(["Qwen2.5", "Qwen2.5", "Qwen2.5", "Qwen2.5", "Qwen3.5", "Qwen3.6", "Qwen3.8", "Qwen4", "Qwen4", "Ornith-1.5"]);
    expect(view.familyOf("meta-llama/Llama-3.1-8B-Instruct")).toBe("Llama-3.1");
    expect(view.familyOf("google/gemma-3-27b-it")).toBe("gemma-3");
    expect(view.familyOf("mistralai/Mistral-7B-Instruct-v0.3")).toBe("Mistral");
    expect(view.familyOf("solo")).toBe("solo");
  });
  test("unarranged, each family is a group: the name with most models first, newer versions first, smaller models first", () => {
    expect(names(view.arrange(SHIPPED, null))).toEqual([
      ["Qwen4", ["Qwen4-35B-A3B", "Qwen4-35B-A3B-4bit"]],
      ["Qwen3.8", ["Qwen3.8-27B"]],
      ["Qwen3.6", ["Qwen3.6-35B-A3B"]],
      ["Qwen3.5", ["Qwen3.5-4B"]],
      ["Qwen2.5", ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-14B", "Qwen2.5-32B"]],
      ["Ornith-1.5", ["Ornith-1.5-35B-A3B"]],
    ]);
  });
  test("a kept arrangement is drawn as kept; models it does not name go to their family's group, made where there is none", () => {
    const saved: view.Arrangement = { v: 1, groups: [
      { id: "group:a", name: "Daily", models: ["Qwen/Qwen3.8-27B", "gone/Old-1B", "Qwen/Qwen4-35B-A3B"] },
      { id: "family:Qwen2.5", name: null, models: ["Qwen/Qwen2.5-32B-Instruct"] },
      { id: "group:b", name: "Empty", models: [] },
    ] };
    expect(names(view.arrange(SHIPPED, saved))).toEqual([
      ["Daily", ["Qwen3.8-27B", "Qwen4-35B-A3B"]],
      ["Qwen2.5", ["Qwen2.5-32B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-14B"]],
      ["Empty", []],
      ["Qwen4", ["Qwen4-35B-A3B-4bit"]],
      ["Qwen3.6", ["Qwen3.6-35B-A3B"]],
      ["Qwen3.5", ["Qwen3.5-4B"]],
      ["Ornith-1.5", ["Ornith-1.5-35B-A3B"]],
    ]);
  });
  test("a family's group emptied goes, unless it was renamed, and its family's models not placed go to it; a model named twice is drawn once", () => {
    const saved: view.Arrangement = { v: 1, groups: [
      { id: "family:Qwen3.5", name: null, models: [] },
      { id: "family:Qwen3.6", name: "Kept", models: [] },
      { id: "group:a", name: "Mine", models: ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B"] },
    ] };
    expect(names(view.arrange(SHIPPED.slice(4, 6), saved))).toEqual([["Kept", ["Qwen3.6-35B-A3B"]], ["Mine", ["Qwen3.5-4B"]]]);
  });
  test("moving a model within its group, into another, and back to its family's group where it was by removing the group it went to", () => {
    const start = view.arrangement(view.arrange(SHIPPED, null));
    const qwen25 = (a: view.Arrangement) => a.groups.find((g) => g.id === "family:Qwen2.5")!.models.map(view.shortName);
    // Down one: before the model two places on, as a drop on a row puts it.
    expect(qwen25(view.moveModel(start, "Qwen/Qwen2.5-0.5B-Instruct", "family:Qwen2.5", 2))).toEqual(["Qwen2.5-1.5B", "Qwen2.5-0.5B", "Qwen2.5-14B", "Qwen2.5-32B"]);
    expect(qwen25(view.moveModel(start, "Qwen/Qwen2.5-32B-Instruct", "family:Qwen2.5", 0))).toEqual(["Qwen2.5-32B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-14B"]);
    const made = view.moveModel(view.addGroup(start, "group:x", "Mine"), "Qwen/Qwen3.8-27B", "group:x", 99);
    expect(names(view.arrange(SHIPPED, made)).slice(0, 3)).toEqual([["Mine", ["Qwen3.8-27B"]], ["Qwen4", ["Qwen4-35B-A3B", "Qwen4-35B-A3B-4bit"]], ["Qwen3.6", ["Qwen3.6-35B-A3B"]]]);
    expect(names(view.arrange(SHIPPED, view.removeGroup(made, "group:x"))).map((g) => g[0])).toEqual(["Qwen4", "Qwen3.8", "Qwen3.6", "Qwen3.5", "Qwen2.5", "Ornith-1.5"]);
    expect(view.moveModel(start, "Qwen/Qwen3.8-27B", "group:nowhere", 0)).toBe(start);
  });
  test("moving and renaming groups; a family's group named by its family, or nothing, is its family's again", () => {
    const start = view.arrangement(view.arrange(SHIPPED, null));
    expect(view.moveGroup(start, "family:Ornith-1.5", 0).groups[0].id).toBe("family:Ornith-1.5");
    expect(view.moveGroup(start, "family:Qwen4", 1).groups.map((g) => g.id).slice(0, 2)).toEqual(["family:Qwen3.8", "family:Qwen4"]);
    const renamed = view.renameGroup(start, "family:Qwen4", "  Fast  ");
    expect(view.arrange(SHIPPED, renamed)[0].label).toBe("Fast");
    expect(view.renameGroup(renamed, "family:Qwen4", "Qwen4").groups[0].name).toBeNull();
    expect(view.renameGroup(renamed, "family:Qwen4", " ").groups[0].name).toBeNull();
    expect(view.renameGroup(view.addGroup(start, "group:x", "Mine"), "group:x", "").groups[0].name).toBe("Mine");
  });
  test("an arrangement read back: its own shape, else none", () => {
    const a = view.arrangement(view.arrange(SHIPPED, null));
    expect(view.readArrangement(JSON.stringify(a))).toEqual(a);
    expect(view.readArrangement(null)).toBeNull();
    expect(view.readArrangement("{")).toBeNull();
    expect(view.readArrangement(JSON.stringify({ v: 2, groups: [] }))).toBeNull();
    expect(view.readArrangement(JSON.stringify({ v: 1, groups: [{ id: "x", name: 3, models: [] }] }))).toBeNull();
  });
});

describe("a model that keeps a part of its file on the disk", () => {
  const file = 28.3 * G, kept = 17.6 * G;
  const split: Catalog = { models: { q: { layers: 40, whole: { size: file, in_memory: kept } }, all: { layers: 40, whole: { size: file } } } };
  const [q, all] = view.models(split, [], null);
  test("is weighed by what it takes in memory; one without that figure by its whole file", () => {
    expect([q.size, all.size]).toEqual([kept, file]);
    expect(view.memoryFit(q, 26 * G)).toMatchObject({ bytes: kept, tone: "yellow" });
    expect(view.memoryFit(all, 26 * G).tone).toBe("red");
  });
  test("the largest model the pool is said to run is one the host takes: it leaves a tenth of what is lent", () => {
    const lends = (gib: number) => view.machines({ ...status, lent: { "mini.gpu": { state: "running", memory_bytes: gib * G } } }, null, NOW);
    expect(view.summary(lends(20), [q, all]).largest).toBe("q");
    expect(view.summary(lends(19), [q, all]).largest).toBe(null);
  });
});

describe("memory fit", () => {
  const fit = (size: number, lent: number | null, fits: boolean | null = null, shortfall: number | null = null, placed: number | null = null) =>
    view.memoryFit({ size: size * G, fits, shortfall: shortfall == null ? null : shortfall * G, placedBytes: placed == null ? null : placed * G }, lent == null ? null : lent * G);
  test("green to half of what the pool lends, yellow above half, orange above 80%, red from 95%, which fills it", () => {
    expect([10, 20, 20.4, 32, 32.4, 37.6, 38, 40, 50].map((gb) => fit(gb, 40, true, null, gb).tone)).toEqual(["green", "green", "yellow", "yellow", "orange", "orange", "red", "red", "red"]);
    // As the page rounds it: 32.3 of 34 shows as 95%, and is red.
    expect(fit(32.3, 34).tone).toBe("red");
    expect(fit(20.1, 40).tone).toBe("green"); // shown as 50%
    expect(fit(20, 40)).toEqual({ bytes: 20 * G, atLeast: true, share: 0.5, tone: "green" });
  });
  test("where only the weights are known, red from where the host turns the model down: over nine tenths of what is lent", () => {
    expect([10, 20.4, 32.4, 36, 36.1, 37.6].map((gb) => fit(gb, 40).tone)).toEqual(["green", "yellow", "orange", "orange", "red", "red"]);
  });
  test("where the layout says it does not fit, it is red whatever its share, and its need counts the context", () => {
    // Weights 10 GB in 40 lent, but its context wants 6 GB more than one machine has: 46 GB, which is more than the weights.
    expect(fit(10, 40, false, 6)).toEqual({ bytes: 46 * G, atLeast: false, share: 46 / 40, tone: "red" });
    expect(fit(10, 40, false).tone).toBe("red");
    expect(fit(10, null, false).tone).toBe("red");
    // A shortfall smaller than the weights' own lack never says less than the weights.
    expect(fit(81, 40, false, 23).bytes).toBe(81 * G);
  });
  test("a served model takes what its layout counts on, context included, not its whole file", () => {
    // The whole file is 28.3 GB; on the 27 GB the PC lends, the layout counts on 20.7.
    expect(fit(28.3, 27, true, null, 20.7)).toEqual({ bytes: 20.7 * G, atLeast: false, share: 20.7 / 27, tone: "yellow" });
    // Filling the pool is red, served or not.
    expect(fit(28.3, 27, true, null, 26).tone).toBe("red");
    expect(fit(10, 40, true).tone).toBe("green");
  });
  test("a pool that lends nothing has room for nothing; one whose lending is not known says no colour", () => {
    expect(fit(1, 0).tone).toBe("red");
    expect(fit(1, null).tone).toBe("none");
    expect(view.memoryFit({ size: null, fits: null, shortfall: null, placedBytes: null }, 40 * G).tone).toBe("none");
  });
  test("with the Mac mini lending and without it: the same model turns from green to red, never green with nothing lent", () => {
    // Evenings the mini lends 32 GB beside the PC's 12; outside its hours only the PC's 12 are lent.
    expect(fit(20.5, 44).tone).toBe("green");
    expect(fit(20.5, 12).tone).toBe("red");
    expect(fit(10, 12).tone).toBe("orange");
  });
  test("the pool's verdict at the chosen context: a context that does not fit makes the model not fit, with its least shortfall", () => {
    const placed: Pool = { models: { m14: { devices: [], why_not: "no room", context: 32768, contexts: {
      "8192": { fits: true, seats: 2 },
      "32768": { fits: false, why: "short", missing: { lend_more: { "mini.gpu": 3 * G, "pc.card": 2 * G }, another_machine: 5 * G } },
    } } } };
    const m14 = view.models(catalog, [], placed).find((m) => m.name === "m14")!;
    expect([m14.fits, m14.shortfall]).toEqual([false, 2 * G]);
    const running = view.models(catalog, [], pool).find((m) => m.name === "m14")!;
    expect([running.fits, running.shortfall, running.placedBytes]).toEqual([true, null, null]);
    const holding: Pool = { models: { m14: { ...pool.models!.m14, holds: { "mini.gpu": { loaded_gib: 3, planned_gib: 9.5 }, "pc.card": { planned_gib: 7.25 } } } } };
    expect(view.models(catalog, [], holding).find((m) => m.name === "m14")!.placedBytes).toBe(16.75 * G);
    const unsaid: Pool = { models: { m14: { ...pool.models!.m14, holds: { "mini.gpu": { loaded_gib: 3 } } } } };
    expect(view.models(catalog, [], unsaid).find((m) => m.name === "m14")!.placedBytes).toBeNull();
    const unweighed = view.models(catalog, [], pool).find((m) => m.name === "m72")!;
    expect([unweighed.fits, unweighed.shortfall]).toEqual([null, null]);
    const nowhere: Pool = { models: { m72: { why_not: "too big", missing: { lend_more: {}, another_machine: 30 * G } } } };
    expect(view.models(catalog, [], nowhere).find((m) => m.name === "m72")!.shortfall).toBe(30 * G);
  });
});

describe("lending now", () => {
  // The Mac mini lends its processor in its hours only; past them the pool reports it held, as at night.
  const night: Pool = { machines: {
    mini: { reported_at: NOW, units: { "mini.cpu": { state: "held", memory_bytes: 26 * G }, "mini.commands": { state: "running", does: "commands", memory_bytes: 11 * G } }, models: {} },
    pc: { reported_at: NOW, units: { "pc.card": { state: "running", memory_bytes: 11 * G }, "pc.cpu": { state: "running", memory_bytes: 16 * G } }, models: {} },
    mbp: { reported_at: NOW, held: "the owner is using this machine", units: { "mbp.cpu": { state: "held", memory_bytes: 4 * G } }, models: {} },
  } };
  const evening: Pool = { machines: { ...night.machines, mini: { ...night.machines!.mini, units: { ...night.machines!.mini.units, "mini.cpu": { state: "running", memory_bytes: 26 * G } } } } };
  const mini: Status = { at: NOW, machine: "mini", paused: false, yielding: { held: false }, lent: { "mini.cpu": { memory_bytes: 26 * G }, "mini.commands": { memory_bytes: null, does: "commands" } }, models: {}, disk_free_bytes: 1 } as unknown as Status;
  test("a unit still serving a model's layers is counted, closed outside its hours or not", () => {
    const serving: Pool = { ...night, models: { m14: { devices: ["mini.cpu", "pc.card"], why_not: null, layers: [{ device: "mini.cpu", first: 1, last: 20 }, { device: "pc.card", first: 21, last: 48 }] } } };
    expect(view.lendingNow(view.machines(mini, serving, NOW))).toBe(53 * G);
    const list = view.machines(mini, serving, NOW);
    expect(view.summary(list, view.models(catalog, list, serving)).lentBytes).toBe(53 * G);
  });
  test("units closed outside their hours, held by their owner or lent to commands are not counted", () => {
    expect(view.lendingNow(view.machines(mini, night, NOW))).toBe(27 * G);
    expect(view.lendingNow(view.machines(mini, evening, NOW))).toBe(53 * G);
    expect(view.lendingNow([])).toBeNull();
  });
  test("the driver's own unit takes its state from the pool's report", () => {
    expect(view.machines(mini, night, NOW).find((m) => m.name === "mini")!.units.find((u) => u.name === "mini.cpu")!.state).toBe("held");
  });
  test("the same models in the evening and at night: yellow and green with the mini lending, red without it", () => {
    const m = { size: 28 * G, fits: null, shortfall: null, placedBytes: null };
    expect(view.memoryFit(m, view.lendingNow(view.machines(mini, evening, NOW))).tone).toBe("yellow");
    expect(view.memoryFit({ ...m, size: 20 * G }, view.lendingNow(view.machines(mini, evening, NOW))).tone).toBe("green");
    expect(view.memoryFit(m, view.lendingNow(view.machines(mini, night, NOW))).tone).toBe("red");
  });
});
