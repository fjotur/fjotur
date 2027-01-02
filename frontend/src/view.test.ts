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
    pc: { reported_at: NOW - 5, paused: false, held: "something fills the screen", units: { "pc.card": { state: "running", memory_bytes: 10 * G } }, models: {} },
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
  const off = view.modelState({ whole: { state: "failed", disconnected: true, error: "a sentence with a path" }, front: { state: "ready" } });
  expect([off.state, off.disconnected, off.noRoom]).toEqual(["failed", true, false]);
  expect(view.modelState({ whole: { state: "failed", error: "no answer" } }).disconnected).toBe(false);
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
    expect(view.unitLabels([u("pc.card0", "RTX 3060"), u("pc.card1", "RTX 3060"), u("pc.cpu", "Ryzen 9", "cpu")], (k) => k)).toEqual(["RTX 3060 #1", "RTX 3060 #2", "cpu Ryzen 9"]); // AMD makes cards too: a processor is said to be one
    expect(view.unitLabels([u("pc.card", null)], (k) => `kind:${k}`)).toEqual(["kind:nvidia"]);
  });

  it("calls a unit lent to command jobs by that use, not a second processor", () => {
    const u = (name: string, commands: boolean) => ({ name, kind: "cpu", hardware: "Intel Core i7-12700K", commands, state: "running", waitingFor: null, lentBytes: null, jobs: null, computing: false, loaded: false });
    expect(view.unitLabels([u("pc.cpu", false), u("pc.programs", true)], (k) => `kind:${k}`)).toEqual(["kind:cpu Intel Core i7-12700K", "kind:commands"]);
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
  const memory = { keep_free_default_gib: 4, keep_free_gib: null, lend_at_most_gib: null, lendable_now_gib: 3.2, cards_gib: 0 };
  const machine = { name: "mbp", system: "Darwin", memory_total_gib: 16, available_gib: 7.2 };
  const here = (of: typeof memory | object) => ({ memory: of as Parameters<typeof view.setupLendable>[0]["memory"], machine });

  it("moves what can be lent by what the owner keeps instead", () => {
    expect(view.setupLendable(here(memory), null)).toBe(3.2);
    expect(view.setupLendable(here(memory), 2)).toBe(5.2);
    expect(view.setupLendable(here(memory), 10)).toBe(0);
    expect(view.setupLendable(here({ ...memory, keep_free_gib: 6 }), 4)).toBe(5.2);
    expect(view.setupLendable(here({ ...memory, lend_at_most_gib: 4 }), 1)).toBe(4);
    // A card lends on top of the processor's share, whatever the owner keeps and whatever caps the processor.
    expect(view.setupLendable(here({ ...memory, cards_gib: 11 }), 10)).toBe(11);
    expect(view.setupLendable(here({ ...memory, cards_gib: 11, lend_at_most_gib: 1 }), null)).toBe(12);
  });

  it("takes the host's word for what fits, until the owner would keep another amount than the host has", () => {
    const m = { needs_gib: 3.1, fits_here: false }; // the host knows better than the two figures it rounded
    expect(view.setupFits(m, here(memory), null)).toBe(false);
    expect(view.setupFits(m, here(memory), 2)).toBe(true);
    expect(view.setupFits(m, here(memory), 5)).toBe(false);
    expect(view.setupFits({ needs_gib: null, fits_here: false }, here(memory), 2)).toBeNull();
    // A host that cannot read its memory says none of it: nothing is worked out from it.
    const unread = { ...memory, keep_free_default_gib: null, lendable_now_gib: null, cards_gib: null };
    expect([view.setupLendable(here(unread), null), view.setupLendable(here(unread), 4), view.setupFits(m, here(unread), 4)]).toEqual([null, null, null]);
  });

  it("says what a model lacks, and what its owner could keep or whether to close programs for it", () => {
    const said = (lacks_gib: number, keep_free_gib: number | null) => ({ available_gib: 7.2, lacks_gib, keep_free_gib, effect: null, closing_helps: true, unfit: false });
    const m = { needs_gib: 4.9, fits_here: false, shortage: said(1.7, 2) };
    expect(view.setupShort(m, here(memory), null)).toEqual({ lacksGib: 1.7, keep: { gib: 2, typed: 2 }, close: true });
    expect(view.setupShort(m, here(memory), 3)).toEqual({ lacksGib: 0.7, keep: { gib: 2, typed: 2 }, close: true });
    // The host's amount is enough, though its rounded figures may come out a hair under: pressed, it says that it fits.
    const hair = { needs_gib: 5.3, fits_here: false, shortage: said(2.1, 2) };
    expect([view.setupLendable(here(memory), 2), view.setupFits(hair, here(memory), 2), view.setupShort(hair, here(memory), 2)]).toEqual([5.2, true, null]);
    expect(view.setupFits(hair, here(memory), 1)).toBe(true);
    // One that fits as the host has it, and no more with what was typed: back to what the host has, its default as nothing typed.
    const fits = { needs_gib: 2.1, fits_here: true };
    expect(view.setupShort(fits, here(memory), null)).toBeNull();
    expect(view.setupShort(fits, here(memory), 6)).toEqual({ lacksGib: 0.9, keep: { gib: 4, typed: null }, close: true });
    expect(view.setupShort(fits, here({ ...memory, keep_free_gib: 3 }), 6)).toEqual({ lacksGib: 1.9, keep: { gib: 3, typed: 3 }, close: true });
    expect(view.setupFits(fits, here(memory), 4)).toBe(true);
    // Too large for keeping less now, but not with programs closed; and one for which the host names no way: other machines are to lend the rest.
    expect(view.setupShort({ needs_gib: 10, fits_here: false, shortage: said(6.8, null) }, here(memory), null)).toEqual({ lacksGib: 6.8, keep: null, close: true });
    expect(view.setupShort({ needs_gib: 12.1, fits_here: false, shortage: null }, here(memory), null)).toBeNull();
    expect(view.setupShort({ ...m, needs_gib: null }, here(memory), null)).toBeNull();
  });

  it("says what is asked before a pool is made that there is too little memory for, by the host's word where it has one", () => {
    const said = { available_gib: 7.1, lacks_gib: 1.8, keep_free_gib: 2, effect: "stops" as const, closing_helps: false, unfit: false };
    const m = { needs_gib: 4.9, fits_here: false };
    expect(view.setupShortage({ ...m, shortage: said }, here(memory), null)).toEqual({ freeGib: 7.1, lacksGib: 1.8, keep: { gib: 2, typed: 2, effect: "stops" }, close: false, unfit: false });
    expect(view.setupShortage({ ...m, shortage: said }, here(memory), 3)).toMatchObject({ lacksGib: 0.8, keep: { gib: 2 } }); // another amount typed: the host's, moved by as much
    expect(view.setupShort({ ...m, shortage: said }, here(memory), null)?.lacksGib).toBe(1.8); // the list says the same
    expect(view.setupShortage({ ...m, shortage: { ...said, keep_free_gib: null, closing_helps: true } }, here(memory), null)).toMatchObject({ keep: null, close: true });
    expect(view.setupShortage({ ...m, shortage: { ...said, keep_free_gib: null, unfit: true } }, here(memory), null)).toMatchObject({ keep: null, close: false, unfit: true });
    expect(view.setupShortage({ ...m, shortage: { ...said, closing_helps: null } }, here(memory), null)).toMatchObject({ close: true, unfit: false }); // not known: it may
    expect(view.setupShortage(m, here(memory), null)).toBeNull(); // the host names no way: nothing is guessed
    // Back to the host's own default, there is nothing to be warned of.
    expect(view.setupShortage({ needs_gib: 2.1, fits_here: true }, here(memory), 6)).toMatchObject({ keep: { gib: 4, typed: null, effect: null } });
    expect(view.setupShortage({ needs_gib: 2.1, fits_here: true }, here(memory), null)).toBeNull();
  });

  it("reads what is missing as the host turns a pool away", () => {
    const said = { available_gib: 3, lacks_gib: 0.4, keep_free_gib: 3.6, effect: "slow" as const, closing_helps: true, unfit: false };
    expect(view.shortageSaid(said)).toEqual({ freeGib: 3, lacksGib: 0.4, keep: { gib: 3.6, typed: 3.6, effect: "slow" }, close: true, unfit: false });
    expect(view.shortageSaid({ ...said, unfit: true })).toEqual({ freeGib: 3, lacksGib: 0.4, keep: null, close: false, unfit: true });
  });

  it("tells apart a model there is enough to start for, not to go on, by what it takes to start and what can be lent", () => {
    const shortage = { available_gib: 5.4, lacks_gib: 0.6, keep_free_gib: 3, effect: "stops" as const, closing_helps: true, unfit: false };
    const m = { needs_gib: 2, starts_gib: 1.2, fits_here: false, shortage };
    const at = (lendable_now_gib: number) => ({ memory: { ...memory, lendable_now_gib }, machine: { ...machine, available_gib: 4 + lendable_now_gib } });
    expect([1.4, 1.2, 1.1, 0].map((lent) => view.setupShortage(m, at(lent), null)?.starts ?? false)).toEqual([true, true, false, false]);
    expect(view.setupShortage(m, at(1.4), 4.5)).not.toHaveProperty("starts"); // more kept: no longer
    expect(view.setupShortage({ ...m, starts_gib: undefined }, at(1.4), null)).not.toHaveProperty("starts"); // an older host does not say
    // The host, by its exact figures, says that it would start: that holds for as long as no more is missing.
    const refused = view.shortageSaid(shortage, true);
    expect(refused.starts).toBe(true);
    expect(view.shortageNow(m, at(1.1), null, refused)?.starts).toBe(true);
    expect(view.shortageNow({ ...m, shortage: { ...shortage, lacks_gib: 0.9 } }, at(1.1), null, refused)?.starts).toBeUndefined();
  });

  it("holds to what the host said as it turned a pool away only until it says otherwise", () => {
    const refused = { freeGib: 2.6, lacksGib: 2.4, keep: null, close: true, unfit: false };
    const at = (available_gib: number, lendable_now_gib: number) => ({ memory: { ...memory, lendable_now_gib }, machine: { ...machine, available_gib } });
    const m = { needs_gib: 1.2, fits_here: false, shortage: { available_gib: 3.8, lacks_gib: 1.2, keep_free_gib: null, effect: null, closing_helps: true, unfit: false } };
    expect(view.shortageNow(m, at(3.8, 0), null, refused)).toMatchObject({ freeGib: 3.8, lacksGib: 1.2 }); // some freed since
    expect(view.shortageNow({ needs_gib: 1.2, fits_here: true }, at(5.4, 1.4), null, refused)).toBeNull(); // and enough
    // Another amount kept, at which its rounded figures are too close to tell: its word holds until that much more is free.
    const close = { needs_gib: 1.5, fits_here: true }, just = { ...refused, freeGib: 7.2, lacksGib: 0.1 };
    expect([view.setupFits(close, at(7.2, 3.2), 5.8), view.shortageNow(close, at(7.2, 3.2), 5.8, just)]).toEqual([null, just]);
    expect(view.shortageNow(close, at(7.3, 3.3), 5.9, just)).toBeNull();
    expect(view.shortageNow(close, at(7.2, 3.2), 5.8, null)).toBeNull();
  });

  it("counts from what is free where nothing can be lent now: the host says 0, however much is missing", () => {
    const none = { memory: { ...memory, lendable_now_gib: 0 }, machine: { ...machine, memory_total_gib: 8, available_gib: 3 } };
    expect([view.setupLendable(none, null), view.setupLendable(none, 2)]).toEqual([0, 1]); // 3 free, 2 kept
    const m = { needs_gib: 2.1, fits_here: false };
    expect(view.setupShort({ ...m, fits_here: true }, none, 5)).toMatchObject({ lacksGib: 4.1 }); // 2.1 + 5 - 3
    expect([view.setupFits(m, none, 2), view.setupFits(m, none, 0.5)]).toEqual([false, true]);
  });

  it("leaves it to the host where its two figures, rounded apart, are too close to tell", () => {
    // 2.99 free of 8 and 2 kept: 0.99 can be lent, said as 0.9. The model takes 1.45, said as 1.5.
    const eight = { memory: { ...memory, keep_free_default_gib: 2, lendable_now_gib: 0.9 }, machine: { ...machine, memory_total_gib: 8, available_gib: 3 } };
    const m = { needs_gib: 1.5, fits_here: false };
    expect([2.5, 2, null, 1.6, 1.5, 1.4, 1].map((keep) => view.setupFits(m, eight, keep))).toEqual([false, false, false, false, null, true, true]);
    expect(view.setupShort(m, eight, 1.5)).toBeNull(); // so a pool can be asked for
  });

  it("recommends what the host would serve, unless there is nothing smaller", () => {
    const models = (chosen: string) => [["a", 0.6], ["b", 1.7], ["c", 4.6]].map(([name, size_gib]) => ({ name: name as string, size_gib: size_gib as number, default: name === chosen }));
    expect([view.setupRecommended(models("b")), view.setupRecommended(models("a")), view.setupRecommended(models("none"))]).toEqual(["b", null, null]);
  });

  it("stays at the step come to while the host starts for a moment after a download, and goes back for longer or for an error", () => {
    const at = (step: "starting" | "downloading" | "measuring", more = {}) => ({ model: "m", step, error: null, started_at: 0, step_for_s: 1, ...more });
    expect([view.setupStep(null, 0), view.setupStep(at("starting"), 0), view.setupStep(at("measuring"), 1)]).toEqual([0, 0, 2]);
    expect([view.setupStep(at("starting"), 1), view.setupStep(at("starting"), 2)]).toEqual([1, 2]);
    expect(view.setupStep(at("starting", { step_for_s: 10 }), 1)).toBe(0);
    expect(view.setupStep(at("starting", { error: { code: "gave_up", error: "meet: x" } }), 1)).toBe(0);
    expect(view.setupStep(at("starting", { step_for_s: undefined }), 1)).toBe(0); // an older host does not say since when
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
    expect(view.downloadPace([], 100, 0)).toBeNull();
    expect(view.downloadPace([{ at: 0, done: 0 }], 100, 0)).toBeNull();
    expect(view.downloadPace([{ at: 0, done: 0 }, { at: 1, done: 10 }], 100, 1)).toBeNull();
  });
  it("takes the pace over the last window and the rest at that pace", () => {
    const pace = view.downloadPace([{ at: 0, done: 0 }, { at: 25, done: 999 }, { at: 40, done: 1000 }, { at: 50, done: 2000 }], 12000, 51);
    expect(pace).toEqual({ perSecond: 100, leftS: 100 });
  });
  it("says nothing while it stands still", () => {
    expect(view.downloadPace([{ at: 0, done: 50 }, { at: 10, done: 50 }], 100, 10)).toBeNull();
    const moved = [{ at: 0, done: 0 }, { at: 10, done: 50 }];
    expect([view.downloadPace(moved, 100, 19)?.leftS, view.downloadPace(moved, 100, 21)]).toEqual([10, null]); // nothing more came since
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

describe("what is happening to a message sent", () => {
  const warmth = (state: "cold" | "warming" | "warm" | "cooling") => view.warmthView({ state } as never, NOW);
  const nothing = { content: "" };
  it("is only sent until the pool says more, and is loading while its model is", () => {
    expect(view.chatStage(null, nothing, null)).toBe("sent");
    expect(view.chatStage(null, nothing, warmth("warm"))).toBe("sent");
    expect(view.chatStage(null, nothing, warmth("cooling"))).toBe("sent");
    expect(view.chatStage(null, nothing, warmth("cold"))).toBe("loading");
    expect(view.chatStage(null, nothing, warmth("warming"))).toBe("loading");
  });
  it("is what the pool said last of it, whatever the model's last report says", () => {
    expect(view.chatStage({ kind: "queued", ahead: 2 }, nothing, warmth("warm"))).toBe("queued");
    expect(view.chatStage({ kind: "reading", reading: { done: 512, total: 4022 } }, nothing, warmth("warming"))).toBe("reading");
  });
  it("is reading also where nothing can say how far", () => {
    expect(view.chatStage({ kind: "reading", reading: null }, nothing, null)).toBe("reading");
  });
  it("is thinking, then writing, once words come, in either way a model marks its thinking", () => {
    expect(view.chatStage(null, { reasoning: "hm", content: "" }, null)).toBe("thinking");
    expect(view.chatStage(null, { content: "<think>hm" }, null)).toBe("thinking");
    expect(view.chatStage(null, { content: "<think>hm</think>Hi" }, null)).toBe("writing");
    expect(view.chatStage(null, { reasoning: "hm", content: "Hi" }, null)).toBe("writing");
  });
});

describe("how long a prompt still takes to read", () => {
  const steady = [1, 2, 3, 4, 5].map((n) => ({ at: n * 2, done: n * 512 })); // 256 a second
  it("is the rest at the pace so far, counted down between two readings", () => {
    expect(view.leftToRead(steady, 5120, 10)).toBe(10);
    expect(view.leftToRead(steady, 5120, 11)).toBe(9);
  });
  it("is not said from too little: fewer than three readings, or all within a moment", () => {
    expect(view.leftToRead(steady.slice(0, 2), 5120, 4)).toBeNull();
    expect(view.leftToRead(steady.map((r) => ({ ...r, at: r.at / 10 })), 5120, 1)).toBeNull();
  });
  it("does not count what was kept from before as read quickly", () => {
    const kept = [{ at: 2, done: 8000 }, { at: 4, done: 8512 }, { at: 6, done: 9024 }];
    expect(view.leftToRead(kept, 9536, 6)).toBe(2);
  });
  it("is not said while the pace changes, or once the next reading is long overdue", () => {
    const slower = [{ at: 0, done: 512 }, { at: 2, done: 1024 }, { at: 4, done: 1536 }, { at: 10, done: 2048 }, { at: 16, done: 2560 }];
    expect(view.leftToRead(slower, 5120, 16)).toBeNull();
    expect(view.leftToRead(steady, 51200, 15)).toBeNull();
  });
  it("is not said once it would be none", () => {
    expect(view.leftToRead(steady, 2816, 11.5)).toBeNull();
  });
  it("a wait is shown as a clock shows it", () => {
    expect([7, 65.9, 3725].map(view.clockText)).toEqual(["0:07", "1:05", "1:02:05"]);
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
    expect(of("loading").map((m) => m.switching)).toEqual([null, { state: "loading", from: "m14", waits: null }]);
    expect(of("went_back").map((m) => m.switching)).toEqual([null, { state: "went_back", to: "m14", reason: { kind: "words", words: "does not fit" } }]);
    expect(of("served").map((m) => m.switching)).toEqual([null, null]);
  });
  test("one that waits for its owner's memory says how much more has to be free, or what else it waits for, and a time only where nothing is missing", () => {
    const waits = (waiting: object) => view.models(catalog, view.machines(status, pool, NOW), pool, { to: "m72", from: "m14", state: "loading", at: NOW - 60, why: null, waiting }, {}, NOW)
      .map((m) => m.switching?.state === "loading" && m.switching.waits);
    expect(waits({ units: ["mini.cpu"], lacks_gib: 1.8, back_after_s: 300 })).toEqual([false, { lacksGib: 1.8, againAt: null, short: null }]);
    expect(waits({ units: ["mini.cpu"], lacks_gib: 0, back_after_s: 300 })).toEqual([false, { lacksGib: null, againAt: NOW + 300, short: null }]);
    const short = { code: "pressure", level: "warn" };
    expect(waits({ units: ["mini.cpu"], lacks_gib: 0, back_after_s: 0, short })).toEqual([false, { lacksGib: null, againAt: null, short }]);
    expect(waits({ units: ["mini.cpu"], lacks_gib: 0, back_after_s: 0, short: null })).toEqual([false, null]); // it only loads
  });
  test("each model says what it lacks itself: the one waited for, and the one before, which may lack less or nothing", () => {
    const lacks = (would: Record<string, number>, lacks_gib: number) => view.models(catalog, view.machines(status, pool, NOW), { ...pool, models: {} }, { to: "m72", from: "m14", state: "loading", at: NOW, why: null, waiting: { units: ["mini.cpu"], lacks_gib, back_after_s: 0 } }, would, NOW)
      .map((m) => [m.lacksFreeGib, m.switching?.state === "loading" ? m.switching.waits?.lacksGib : null]);
    expect(lacks({ m14: 0.8, m72: 1.3 }, 1.3)).toEqual([[0.8, null], [1.3, 1.3]]);
    expect(lacks({ m14: 0, m72: 0.5 }, 0.5)).toEqual([[null, null], [0.5, 0.5]]);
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
  describe("deleting a model's files", () => {
    const unit = { state: "running", memory_bytes: G };
    const at = (files: object, more: object = {}) => ({ units: { u: unit }, reported_at: NOW, model_files: { m72: files }, ...more });
    const listOf = (machines: object, own: object = {}) => view.machines({ ...status, model_files: { m72: own } } as never, { models: {}, machines } as unknown as Pool, NOW);
    test("it reaches the machines that answer, each with what it frees; one that is away keeps its own", () => {
      const list = listOf({ pc: at({ disk_bytes: 5 * G }), none: at({ disk_bytes: 0 }), mine: at({ disk_bytes: 0 }, { models: { m72: { whole: { state: "ready" } } } }), no: { units: { u: unit }, reported_at: NOW, models: { m72: { whole: { state: "ready" } } } }, old: at({ disk_bytes: 3 * G }, { reported_at: NOW - 9999 }) }, { disk_bytes: 2 * G });
      expect(view.filesOf("m72", list)).toEqual({ on: [{ machine: status.machine, bytes: 2 * G }, { machine: "pc", bytes: 5 * G }], away: ["old"], older: ["no"], ownFolder: ["mine"] });
      expect(view.filesOf("m14", list)).toEqual({ on: [], away: [], older: [], ownFolder: [] });
    });
    test("what is freed counts only what was deleted, and a machine that did not is named with why", () => {
      const said = (state: string, more: object = {}) => at({ disk_bytes: 1, removal: { state, at: NOW - 20, by: "mini", ...more } });
      const list = listOf({ pc: said("failed", { why: "in_use" }), a: said("done", { freed_bytes: 4 * G }), b: said("waiting"), c: said("waiting", { at: NOW - 100 }), d: said("failed", { why: "new_code", words: "said in English" }) , e: said("failed", { why: "expired" }) });
      expect(view.removalOf("m72", list, NOW)).toEqual({ freed: 4 * G, going: ["b"], not: [{ machine: "pc", why: "in_use", words: "in_use" }, { machine: "c", why: "away", words: "?" }, { machine: "d", why: "error", words: "said in English" }, { machine: "e", why: "away", words: "expired" }] });
      expect(view.removalOf("m72", list, NOW + 3600)).toBeNull(); // no longer news
    });
    test("every reason a machine may give has words in each language", () => {
      for (const words of Object.values(RESOURCES) as Record<string, string>[]) for (const why of ["in_use", "own_use", "own_folder", "not_ours", "link", "away", "error"]) expect(words[`files.not.${why}`]).toContain("{{machine}}");
    });
  });
  test("a download that failed is known as one still wanted, from the driver's list alone", () => {
    const list = view.machines(status, pool, NOW);
    expect(view.models(catalog, list, pool, null, {}, undefined, ["m72"]).filter((m) => m.wanted).map((m) => m.name)).toEqual(["m72"]);
    expect(view.models(catalog, list, pool).some((m) => m.wanted)).toBe(false);
  });
  test("a download goes to the driver and to every machine that runs models and may see what is asked, but not to one that has it", () => {
    const unit = (does?: "commands") => ({ state: "running", memory_bytes: G, ...(does ? { does } : {}) });
    const p = { models: {}, machines: { pc: { units: { "pc.card": unit() } }, lent: { role: "supplier", units: { "lent.card": unit() } }, jobs: { units: { "jobs.cpu": unit("commands") } } } } as unknown as Pool;
    const list = view.machines(status, p, NOW), own = list.find((m) => m.own)!.name;
    expect(view.downloadsTo({ ready: [] }, list, own)).toEqual([own, "pc"]);
    expect(view.downloadsTo({ ready: [own] }, list, own)).toEqual(["pc"]);
    expect(view.downloadsTo({ ready: [] }, list, "pc")[0]).toBe("pc"); // the driver first
  });
  test("a retired model is shown while the pool serves it or its files are here, and says what takes its place", () => {
    const old: Catalog = { models: { ...catalog.models, m14: { ...catalog.models.m14, retired: { instead: "m72" } } } };
    const none = { models: {}, machines: {} } as Pool;
    const here = (roles: object) => view.machines({ ...status, models: roles } as Status, none, NOW);
    expect(view.models(old, view.machines(status, pool, NOW), pool).map((m) => [m.name, m.retired, m.served])).toEqual([["m14", "m72", true], ["m72", null, false]]);
    expect(view.models(old, here({}), none).map((m) => m.name)).toEqual(["m72"]);
    expect(view.models(old, here({ m14: { whole: { state: "ready" } } }), none).map((m) => m.name)).toEqual(["m14", "m72"]);
  });
  test("a pool on a retired model may switch, or download the other first; one that has left it is offered nothing", () => {
    const old: Catalog = { models: { ...catalog.models, m14: { ...catalog.models.m14, retired: { instead: "m72" } } } };
    const step = (state: string | null, p: Pool = pool, change: Parameters<typeof view.models>[3] = null) => {
      const s = { ...status, models: { m14: { whole: { state: "ready" } }, ...(state ? { m72: { whole: { state } } } : {}) } } as unknown as Status;
      const all = view.models(old, view.machines(s, p, NOW), p, change);
      return view.retiredStep(all.find((m) => m.name === "m14")!, all);
    };
    expect([step(null), step("downloading"), step("ready")]).toEqual(["download", null, "switch"]);
    expect(step("ready", { models: { m72: {} }, machines: {} } as Pool)).toBeNull();
    expect(step("ready", pool, { to: "m72", from: "m14", state: "loading", at: NOW, why: null })).toBeNull();
    expect(view.serveRefused("retired", { instead: "x/m72" }, "x/m14")).toEqual({ key: "serve.retired", vars: { model: "m14", instead: "m72" } });
  });
  test("a refusal says what to do; one any change may meet is left to the page", () => {
    expect(view.serveRefused("does_not_fit", { short_gib: 12 }, "google/gemma-4-31B-it")?.vars?.more).toBe("12 GB");
    // Lent enough, with too little of it free beside what the owner keeps: lending more would not help.
    expect(view.serveRefused("does_not_fit", { short_gib: 1.3, needs_gib: 5.2, lent_gib: 8 }, "m72")).toEqual({ key: "serve.noRoomFree", vars: { model: "m72", more: "1.3 GB" } });
    expect(view.serveRefused("does_not_fit", { short_gib: 4, needs_gib: 12, lent_gib: 8 }, "m72")?.key).toBe("serve.noFit");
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
  test("a group dropped before another, after the last, or where it is", () => {
    const start = view.arrangement(view.arrange(SHIPPED, null)), ids = (a: view.Arrangement) => a.groups.map((g) => g.id.slice("family:".length));
    const [first, second, ...rest] = ids(start);
    expect(ids(view.dropGroup(start, `family:${first}`, null))).toEqual([second, ...rest, first]);
    expect(ids(view.dropGroup(start, `family:${first}`, `family:${rest[0]}`))).toEqual([second, first, ...rest]);
    expect(ids(view.dropGroup(start, `family:${rest.at(-1)}`, `family:${first}`))).toEqual([rest.at(-1), first, second, ...rest.slice(0, -1)]);
    expect(view.dropGroup(start, `family:${first}`, `family:${first}`)).toBe(start);
    expect(view.dropGroup(start, `family:${first}`, "group:gone")).toBe(start);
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

test("a model that does not fit now is marked with when enough is lent, and only then", () => {
  const most = { bytes: 53 * G, from: NOW + 3600, until: NOW + 7200 };
  const m = { lacksFreeGib: null };
  const fit = (bytes: number | null, tone: view.FitTone = "red") => ({ bytes, atLeast: true, share: null, tone });
  expect(view.fitsFrom(m, fit(28 * G), most, NOW)).toBe(NOW + 3600);
  expect(view.fitsFrom(m, fit(47.7 * G), most, NOW)).toBe(NOW + 3600); // nine tenths of it, what a layout fills
  expect(view.fitsFrom(m, fit(48 * G), most, NOW)).toBeNull();
  expect(view.fitsFrom(m, fit(10 * G, "green"), most, NOW)).toBeNull();
  expect(view.fitsFrom(m, fit(28 * G), { ...most, from: null }, NOW)).toBeNull();
  expect(view.fitsFrom(m, fit(28 * G), { ...most, from: NOW - 10 }, NOW)).toBeNull(); // an old copy of the pool
  expect(view.fitsFrom(m, fit(null), most, NOW)).toBeNull();
  expect(view.fitsFrom(m, fit(28 * G), null, NOW)).toBeNull();
  expect(view.fitsFrom(m, fit(28 * G), undefined, NOW)).toBeNull();
  expect(view.fitsFrom({ lacksFreeGib: 1.2 }, fit(28 * G), most, NOW)).toBeNull(); // short of what the owner keeps, which no hours free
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

describe("the most a machine is offered to lend", () => {
  const rows = (memory: object | null, lentGib = 0) => view.lendRows({
    ...status, yield: { memory }, lendable: { gpu: { kind: "mac", memory_total_bytes: 8 * G }, card: { kind: "nvidia", memory_total_bytes: 12 * G } },
    lent: { "mini.gpu": { state: "running", memory_bytes: lentGib * G } },
  } as unknown as Status).map((r) => r.maxGib);
  const small = { total_gib: 8, keep_free_gib: null, keep_free_default_gib: 4, lend_at_most_gib: null };
  test("is what its owner does not keep, and no more than the owner lends; a card's is its own", () => {
    expect(rows(small)).toEqual([4, 12]);
    expect(rows({ ...small, keep_free_gib: 2 })).toEqual([6, 12]);
    expect(rows({ ...small, lend_at_most_gib: 3 })).toEqual([3, 12]);
  });
  test("is never less than is lent now", () => {
    expect(rows(small, 6)).toEqual([6, 12]);
    expect(rows({ ...small, lend_at_most_gib: 3 }, 6)).toEqual([6, 12]);
    expect(rows(null, 6)).toEqual([6, 12]);
  });
  test("is all but what the system needs where the host cannot read memory", () => {
    expect(rows(null)).toEqual([0, 12]);
    // Just started: no amount yet, but what its owner set is known.
    const unread = { total_gib: null, keep_free_gib: null, keep_free_default_gib: null, lend_at_most_gib: null };
    expect(rows(unread)).toEqual([0, 12]);
    expect(rows({ ...unread, keep_free_gib: 2 })).toEqual([6, 12]);
    expect(rows({ ...unread, keep_free_gib: 2, lend_at_most_gib: 5 })).toEqual([5, 12]);
  });
});

describe("models stopped for their owner's memory", () => {
  const why = { code: "below_keep" as const, short_gib: 0.6 };
  const tight = { code: "pressure" as const, level: "warn" as const };
  const held = (memory: object, yielding: object = { held: true, why: "x", for: "memory" }, more: object = {}) =>
    ({ ...status, yielding, yield: { memory: { short: null, ...memory } }, ...more }) as unknown as Status;
  const mini = (s: Status) => view.machines(s, null, NOW)[0];
  const out = (said: object) => ({ stepped_aside: { "mini.gpu": { for_s: 5, why, ...said } } });

  test("say how much is lacking, and no time beside it", () => {
    const m = mini(held(out({ back_after_s: 420, lacks_gib: 1.3 })));
    expect([m.state, m.stopped]).toEqual(["yielded", { lacksGib: 1.3, againAt: null, short: null }]); // no time beside it: with that missing it does not come back then
  });
  test("say no time once it is over and memory alone is waited for, and no amount once enough is free", () => {
    expect(mini(held(out({ back_after_s: 0, lacks_gib: 1.3 }))).stopped).toEqual({ lacksGib: 1.3, againAt: null, short: null });
    expect(mini(held(out({ back_after_s: 420, lacks_gib: 0 }))).stopped).toEqual({ lacksGib: null, againAt: NOW + 420, short: null }); // by the clock of what said so
  });
  test("say what still keeps them where there is neither: enough is free, and the system calls memory tight", () => {
    expect(mini(held({ ...out({ back_after_s: 0, lacks_gib: 0 }), short: tight })).stopped).toEqual({ lacksGib: null, againAt: null, short: tight });
    expect(mini(held({ ...out({ back_after_s: 420, lacks_gib: 1.3 }), short: tight })).stopped?.short).toBeNull();
    expect(mini(held({ ...out({ back_after_s: 420, lacks_gib: 0 }), short: tight })).stopped).toEqual({ lacksGib: null, againAt: null, short: tight });
  });
  test("are said to be stopped, no more, by a host that does not say the rest", () => {
    const nothing = { lacksGib: null, againAt: null, short: null };
    expect(mini(held({ stepped_aside: ["mini.gpu"] })).stopped).toEqual(nothing);
    expect(mini(held({ stepped_aside: { "mini.gpu": { for_s: 5, back_after_s: "soon" } } })).stopped).toEqual(nothing);
  });
  test("are said not to have started, with what would help, where they have not run yet, and to start soon once there is room", () => {
    const shortage = { available_gib: 3.6, lacks_gib: 1.3, keep_free_gib: 2, effect: "stops", closing_helps: true, unfit: false };
    const m = mini(held(out({ not_started: true, back_after_s: 0, lacks_gib: 1.3, shortage })));
    expect(m.stopped).toEqual({ lacksGib: 1.3, againAt: null, short: null, notStarted: { freeGib: 3.6, lacksGib: 1.3, keep: { gib: 2, typed: 2, effect: "stops" }, close: true, unfit: false } });
    expect(mini(held(out({ not_started: true, back_after_s: 0, lacks_gib: 0, shortage: null }))).stopped).toEqual({ lacksGib: null, againAt: null, short: null, notStarted: null });
    const both = { stepped_aside: { "mini.gpu": { for_s: 5, back_after_s: 0, lacks_gib: 1.3, not_started: true, shortage }, "mini.cpu": { for_s: 5, back_after_s: 420, lacks_gib: 1.3 } } };
    expect(mini(held(both)).stopped).not.toHaveProperty("notStarted"); // one of them did run
  });
  test("are not what is said of a machine its owner uses, or one paused", () => {
    expect(mini(held(out({ back_after_s: 420, lacks_gib: 1.3 }), { held: true, why: "x", for: "full_screen" })).stopped).toBeNull();
    expect(view.stoppedForMemory(view.machines(held(out({ back_after_s: 420 }), undefined, { paused: true }), null, NOW))).toEqual([]);
  });
  test("on another machine are told by what it says of itself, and apart from those held for other reasons", () => {
    const aside = { units: ["pc.card"], why, back_after_s: 60, lacks_gib: 2 };
    const pc = pool.machines!.pc;
    const list = view.machines(status, { ...pool, machines: { pc: { ...pc, held: null, held_for: null, aside }, tv: { ...pc, held_for: "full_screen", aside } } } as Pool, NOW);
    expect(list.map((m) => [m.name, m.state, m.heldFor])).toEqual([["mini", "loaded", null], ["pc", "yielded", "memory"], ["tv", "yielded", "full_screen"]]);
    expect(view.stoppedForMemory(list).map((m) => [m.name, m.stopped])).toEqual([["pc", { lacksGib: 2, againAt: null, short: null }]]);
    expect(view.holding(list)).toEqual(["tv"]);
  });
  test("are waited for on their machine's rows, which its owner has not held back; a command job there still runs", () => {
    const lent = { ...status.lent, "mini.commands": { state: "running", does: "commands", jobs: { running: 1 } } };
    const m = mini({ ...held(out({ back_after_s: 0, lacks_gib: 1.3 })), lent } as Status);
    expect(Object.fromEntries(m.units.map((u) => [u.commands, view.unitState(m, u)]))).toEqual({ false: "waiting", true: "jobs" });
    const used = mini(held(out({ lacks_gib: 1.3 }), { held: true, why: "x", for: "full_screen" }));
    expect(view.unitState(used, used.units[0])).toBe("yielded");
  });
  test("are the one reason nothing runs, whatever else is away, unless a model needs that too", () => {
    const pc = pool.machines!.pc, aside = { units: ["pc.card"], why, back_after_s: 0, lacks_gib: 2 };
    const list = view.machines(status, { ...pool, machines: { pc: { ...pc, held: null, held_for: null, aside }, tv: { ...pc, paused: true } } } as Pool, NOW);
    const lent = view.lendingNow(list)!, model = (size: number | null, whyNot: string | null = "x") => ({ size, whyNot });
    expect(view.holdingToo(list, [model(lent / 2), model(lent * 2)])).toEqual([]);
    expect(view.holdingToo(list, [model(lent * 2), model(lent / 2, null)])).toEqual(["tv"]);
    expect([view.holdingToo(list, []), view.holdingToo(list, [model(null)])]).toEqual([[], []]); // not known: nobody is sent to see to it
    expect(view.holdingToo(list.filter((m) => m.name !== "pc"), [model(1)])).toEqual(["tv"]);
  });
  test("leave what their machine lends counted, as the host weighs another model by it; its owner's use of it does not", () => {
    const lent = (s: Status) => view.lendingNow(view.machines(s, null, NOW));
    expect(lent(held(out({ back_after_s: 420, lacks_gib: 1.3 })))).toBe(48 * G);
    expect(lent(held(out({ back_after_s: 420 }), { held: true, why: "x", for: "full_screen" }))).toBe(0);
  });
  test("a model that would be stopped so is not one that fits, where the host says how much it would lack", () => {
    const list = view.machines(status, pool, NOW);
    const [, m72] = view.models(catalog, list, pool, null, { m14: 1.3, m72: 1.3 });
    const [m14] = view.models(catalog, list, pool, null, { m14: 1.3 });
    expect([m14.lacksFreeGib, m72.lacksFreeGib]).toEqual([null, 1.3]); // the one running is there
    expect(view.memoryFit(m72, 500 * G).tone).toBe("red");
    // Asked about before it is run, unless its weights (70 GiB) are too much for what is lent whatever the answer.
    expect([view.mayStop(m72, 500 * G), view.mayStop(m72, null), view.mayStop(m72, 70 * G), view.mayStop(m14, 500 * G)]).toEqual([true, true, false, false]);
    expect(view.memoryFit({ ...m72, lacksFreeGib: null }, 500 * G).tone).toBe("green");
  });
  test("how much more has to be free is not said of a model too large for what is lent: freeing it would not run it", () => {
    const large = { size: 18 * G, lacksFreeGib: 0.7 }, small = { size: 1.7 * G, lacksFreeGib: 0.7 }; // as seen on a pool that lent 2.6 GiB
    expect([view.lacksToRun(large, 2.6 * G), view.lacksToRun(small, 2.6 * G)]).toEqual([null, 0.7]);
    expect(view.memoryFit({ ...large, fits: null, shortfall: null, placedBytes: null }, 2.6 * G)).toMatchObject({ tone: "red", atLeast: true }); // which is said beside it
    expect(view.lacksToRun({ ...small, lacksFreeGib: null }, 2.6 * G)).toBeNull();
  });
});

test("a model that does not write code is said not to, with the one to use where the catalog names one, and of the others nothing", () => {
  const models = { small: { layers: 1, coding: "no" as const }, untried: { layers: 1 }, good: { layers: 1, coding: "recommended" as const } };
  expect(["small", "untried", "good", "elsewhere"].map((m) => view.notForCoding({ models }, m))).toEqual([{ use: "good" }, null, null, null]);
  expect(view.notForCoding({ models: { small: models.small } }, "small")).toEqual({ use: null });
  expect(view.notForCoding(null, "small")).toBeNull();
});

describe("a model served shorter than was set, or remembering nothing", () => {
  const placed = { devices: ["pc.card"], layout: "x", layers: [{ device: "pc.card", first: 1, last: 48 }], context: 32768, contexts: {} };
  const of = (more: object, units: object = {}) => view.models({ models: { m14: { layers: 48 } } } as unknown as Catalog, [], { models: { m14: { ...placed, ...more } }, machines: { pc: { units } } } as unknown as Pool)[0];
  it("names the devices lent only in hours that have not begun, only where it is known when it is back", () => {
    const units = { "pc.card": { state: "held", hours: "22:00-08:00", open: false }, "pc.cpu": { state: "held", hours: "22:00-08:00", open: true }, "pc.gone": { state: "held" }, "pc.programs": { state: "held", does: "commands", hours: "22:00-08:00", open: false }, "pc.two": { state: "running" } };
    expect(of({ context_asked: 65536, context_back_at: 1_800_000_000 }, units).less).toEqual({ length: { now: 32768, asked: 65536 }, seats: null, forKept: false, backAt: 1_800_000_000, away: [{ machine: "pc", unit: "pc.card" }] });
    expect(of({ context_asked: 65536, context_back_at: null }, units).less).toEqual({ length: { now: 32768, asked: 65536 }, seats: null, forKept: false, backAt: null, away: [] });
    expect(of({ context_asked: 65536, context_for_kept: true }).less?.forKept).toBe(true);
  });
  it("offers one to four at once, with what each would keep or lacks, one not worked out yet as not known, and nothing by an older host", () => {
    const seat_choices = { 2: { fits: true, kept: 0 }, 1: { fits: true, kept: 1 }, 4: { fits: false, why: "x", missing: { another_machine: 5 } } };
    expect(of({ seats: 2, seat_choices }).seatChoices.map((c) => [c.seats, c.fits, c.kept, c.short !== null])).toEqual([[1, true, 1, false], [2, true, 0, false], [3, null, null, false], [4, false, null, true]]);
    expect(of({ seats: 6, seat_choices: {} }).seatChoices.map((c) => c.fits)).toEqual([null, null, null, null]); // all still to be worked out
    expect(of({}).seatChoices).toEqual([]);
  });
  it("says so of fewer at once than was set, by itself or with the length", () => {
    expect(of({ context_asked: 32768, seats: 2, seats_asked: 4 }).less).toMatchObject({ length: null, seats: { now: 2, asked: 4 } });
    expect(of({ context_asked: 65536, seats: 1, seats_asked: 4 }).less).toMatchObject({ length: { now: 32768, asked: 65536 }, seats: { now: 1, asked: 4 } });
  });
  it("says nothing where it is as long as was set, by an older host, and while it is measured", () => {
    for (const more of [{ context_asked: 32768, seats: 2, seats_asked: 2 }, { seats: 1, seats_asked: null }, {}, { context_asked: 65536, measuring: { since: 0, step: "layers" } }]) expect(of(more).less, JSON.stringify(more)).toBeNull();
  });
  it("names the longest shorter length that remembers, how many at once would, or neither", () => {
    const contexts = { 8192: { fits: true, kept: 4 }, 16384: { fits: true, kept: 1 }, 24576: { fits: true, kept: 0 }, 32768: { fits: true, kept: 0 }, 65536: { fits: true, kept: 2 } };
    expect(of({ kept: 0, contexts, kept_if: { seats: 1, kept: 1 } }).rereads).toEqual({ length: 16384, seats: 1 });
    expect(of({ kept: 0, kept_if: null }).rereads).toEqual({ length: null, seats: null });
    expect([of({ kept: 1, contexts }).rereads, of({}).rereads]).toEqual([null, null]);
  });
});

test("the driver's page turns the API on and off for the owner's other machines, not for itself or one lent in", () => {
  const seen: Pool = { machines: { pc: { reported_at: NOW }, laptop: { display_name: "Study", reported_at: NOW }, friend: { role: "supplier", reported_at: NOW } } };
  const own = { machine: "mini", at: NOW, driver: true } as Status;
  const askers = (api_on?: string[]) => view.askers(view.machines(own, { ...seen, api_on }, NOW), { ...seen, api_on });
  expect(askers(["laptop"])).toEqual([{ name: "pc", label: "pc", on: false }, { name: "laptop", label: "Study", on: true }]);
  expect(askers(["mini", "gone"])?.filter((m) => m.on)).toEqual([{ name: "gone", label: "gone", on: true }]);
  expect(askers()).toBeNull(); // not said: nothing is shown as off that may be on
});

test("a machine is offered to be taken out only once it has not been heard of for more than a day, and never this one", () => {
  const day = 24 * 3600, now = 10 * day;
  const gone = (reportedAt: number | null, own = false) => view.maybeGone({ own, reportedAt }, now);
  expect([gone(now - day - 1), gone(now - day), gone(now - 60), gone(null), gone(now - 5 * day, true)]).toEqual([true, false, false, false, false]);
});

describe("a page open on a machine with another clock", () => {
  const pool = (said_at: number, age_s?: number): Pool => ({ said_at, age_s, machines: { pc: { units: {}, reported_at: said_at - 30 }, tv: { units: {}, reported_at: said_at - 26 * 3600 } } } as unknown as Pool);
  const seen = (p: Pool, now: number) => view.machines(null, view.poolInPageTime(p, NOW), now).map((m) => [m.name, m.state === "offline", view.maybeGone(m, now)]);
  test("how long a machine has been quiet is told by the driver's clock, a day ahead or behind of the page's", () => {
    const right = [["pc", false, false], ["tv", true, true]];
    for (const off of [0, 25 * 3600, -25 * 3600]) expect(seen(pool(NOW + off, 2), NOW), String(off)).toEqual(right);
    expect(seen(pool(NOW + 25 * 3600, 2), NOW + 60)).toEqual([["pc", true, false], ["tv", true, true]]); // no answer for a minute
  });
  test("a host that does not say how old its report is has its times taken as they are", () => {
    expect(view.poolInPageTime(pool(NOW - 5), NOW)?.machines?.pc.reported_at).toBe(NOW - 35);
    expect([view.toPageTime(null, 2, NOW), view.toPageTime(5, null, NOW)]).toEqual([0, 0]);
  });
  test("this machine's own report too", () => {
    expect(view.statusInPageTime({ ...status, at: 1000, age_s: 3 }, NOW)?.at).toBe(NOW - 3);
  });
});
