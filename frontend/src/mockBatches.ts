// Made-up batches for working on the batch screens without a pool: one already under way on both machines, and
// any handed in from the page, which move along with the clock.
import type { Batch, BatchPiece, BatchShape, NewBatch } from "./host";

// Things people have at home: notes to sum up, receipts to put in a table.
const SAMPLE: Record<string, string>[] = [
  { 日期: "2025-11-02", 店家: "全聯 民生店", 金額: "1,286", 類別: "日用品" },
  { 日期: "2025-11-03", 店家: "台灣高鐵", 金額: "1,490", 類別: "交通" },
  { 日期: "2025-11-05", 店家: "鼎泰豐 信義店", 金額: "2,350", 類別: "餐飲" },
  { 日期: "", 店家: "誠品書店", 金額: "680", 類別: "其他" },
];
const TEXT = [
  "週會：確認 12 月上線的日期，設計稿再改一輪。待辦：把新的時程寄給大家。",
  "讀書筆記《原子習慣》：小改變要靠環境撐起來。待辦：把手機移出臥室。",
  "京都四天三夜，第二天去嵐山、第三天留給奈良。待辦：訂 1 月 12 日的住宿。",
];
const TOPICS = ["週會", "讀書筆記", "旅行規劃", "健身紀錄", "想法", "課堂筆記"];
const REDONE = new Set<number>(); // pieces a continuing batch did another way
const FAILED = new Map<number, [string, string]>([[22, ["empty", "the answer was empty"]], [51, ["cut_off", "the answer was cut off at max_tokens"]], [8, ["refused", "the model refused"]]]);

interface Kept {
  batch: Batch;
  places: string[];
  started: number; // the clock when it began to move
  rate: number; // pieces a second
  head: number; // pieces done when it began to move
}

function value(shape: BatchShape, n: number): BatchPiece["value"] {
  if (shape.kind === "text") return TEXT[n % TEXT.length];
  const row = SAMPLE[n % SAMPLE.length];
  return Object.fromEntries(shape.names.map((name) => [name, row[name] ? row[name] : null]));
}

export function mockBatches(clock: () => number) {
  const kept: Kept[] = [];
  const drafts = new Map<string, string>(); // draft plan -> the batch it redoes pieces of
  let made = 0;
  const id = () => `batch_${(0x5eed0000 + made++).toString(16).padStart(16, "0")}`;
  const opened = clock();
  kept.push({
    batch: {
      id: id(), model: "Qwen/Qwen4-35B-A3B", instruction: "幫每篇筆記寫兩三句摘要，最後列出裡面提到的待辦。",
      shape: { kind: "text" }, source: "web", trial: false, created_at: opened - 3 * 3600, state: "running",
      counts: { total: 1284, done: 0, failed: 0, waiting: 0, running: 0, unreadable: 0, too_long: 0 },
      held: {}, machines: ["mini.gpu", "pc.card"], yielded: 2, plan: "plan_mock_notes",
    },
    places: Array.from({ length: 1284 }, (_, n) => {
      const month = String((n % 12) + 1).padStart(2, "0");
      const day = String((n * 7) % 28 + 1).padStart(2, "0");
      return `筆記/${2023 + (n % 3)}/${month}-${day} ${TOPICS[n % TOPICS.length]}.md`;
    }),
    started: opened, rate: 0.9, head: 812,
  });

  // Where a batch stands now: done pieces grow with the clock; a few fail on the way.
  function now(k: Kept): Batch {
    const b = k.batch;
    if (b.state === "cancelled") return structuredClone(b);
    const total = b.counts.total - (b.counts.unreadable ?? 0) - (b.counts.too_long ?? 0);
    const finished = Math.min(total, k.head + Math.floor((clock() - k.started) * k.rate));
    const failed = [...FAILED.keys()].filter((n) => n < finished && n < total).length;
    const running = finished < total ? Math.min(3, total - finished) : 0;
    const counts = { ...b.counts, done: finished - failed, failed, running, waiting: total - finished - running };
    const over = finished >= total;
    const rate = over ? null : k.rate * 60;
    return {
      ...structuredClone(b), counts, state: over ? "done" : b.state, ended_at: over ? (b.ended_at ?? clock()) : null,
      rate_per_minute: rate, eta_s: over ? null : Math.round((total - finished) / k.rate), held: over ? {} : b.held,
    };
  }

  function pieces(k: Kept): BatchPiece[] {
    const b = now(k);
    const total = b.counts.total;
    const finished = b.counts.done + b.counts.failed;
    return Array.from({ length: total }, (_, n): BatchPiece => {
      const place = k.places[n] ?? `#${n + 1}`;
      if (n >= total - (b.counts.unreadable ?? 0)) return { n, place, state: "unreadable", value: null, code: "unreadable", reason: "no text could be read (a scanned PDF?)" };
      if (n < finished || (b.state === "done" && n < total)) {
        if (FAILED.has(n)) return { n, place, state: "failed", value: null, code: FAILED.get(n)![0], reason: FAILED.get(n)![1], machines: ["mini.gpu"] };
        if (REDONE.has(n)) return { n, place, state: "done", value: value(b.shape ?? { kind: "text" }, n), machines: ["mini.gpu"], plan: "plan_mock_redo", batch: b.continued_by?.[0] ?? null };
        return { n, place, state: "done", value: value(b.shape ?? { kind: "text" }, n), machines: [n % 3 ? "mini.gpu" : "pc.card"] };
      }
      return { n, place, state: "waiting", value: null };
    });
  }

  const find = (bid: string) => {
    const k = kept.find((x) => x.batch.id === bid);
    if (!k) throw Object.assign(new Error("no such batch"), { code: "not_found" });
    return k;
  };

  return {
    // Whether any is being computed, so that the made-up pool says it is at work.
    computing: () => kept.some((k) => now(k).counts.running > 0),
    list: async () => kept.map(now).reverse(),
    get: async (bid: string) => now(find(bid)),
    results: async (bid: string) => pieces(find(bid)),
    submit: async (nb: NewBatch): Promise<Batch> => {
      // Each file is a piece, except a sheet, which the mock counts as twelve rows.
      const places = nb.files.flatMap((f) => (/\.(csv|xlsx)$/i.test(f.name) ? Array.from({ length: 12 }, (_, r) => `${f.name}, row ${r + 2}`) : [f.name]));
      const unreadable = nb.files.filter((f) => /scan/i.test(f.name)).length;
      const total = nb.trial ? Math.min(3, places.length) : places.length;
      const k: Kept = {
        batch: {
          id: id(), model: nb.model, instruction: nb.instruction, shape: nb.shape, source: "web", trial: Boolean(nb.trial), trial_of: nb.trial ? places.length : undefined, created_at: clock(),
          start_at: nb.start_at ?? null, state: nb.start_at && nb.start_at > clock() ? "scheduled" : "running",
          counts: { total, done: 0, failed: 0, waiting: total, running: 0, unreadable: nb.trial ? 0 : unreadable, too_long: 0 }, machines: ["mini.gpu", "pc.card"], yielded: 0,
        },
        places: nb.trial ? (nb.chosen ?? [0, Math.floor(places.length / 2), places.length - 1]).map((n) => places[n]).filter(Boolean) : places,
        started: clock(), rate: nb.trial ? 1 : 0.4, head: 0,
      };
      kept.push(k);
      return now(k);
    },
    retry: async (bid: string) => {
      const k = find(bid);
      for (const n of [...FAILED.keys()]) FAILED.delete(n);
      return now(k);
    },
    // Another way: a draft naming the failed pieces; starting it folds them back into the batch as done.
    draft: async (bid: string, instruction: string) => {
      const b = now(find(bid));
      const failed = pieces(find(bid)).filter((p) => p.state === "failed");
      drafts.set(`plan_mock_${made}`, bid);
      return { plan: `plan_mock_${made++}`, replaces: typeof b.plan === "string" ? b.plan : null, spec_hash: "9c41e2a7", items: failed.map(({ n, place, code }) => ({ n, place: place ?? "", code })), diff: { instruction: [b.instruction, instruction] as [string, string] } };
    },
    start: async (plan: string) => {
      const k = find(drafts.get(plan)!);
      for (const n of [...FAILED.keys()]) { REDONE.add(n); FAILED.delete(n); }
      k.batch.continued_by = [...(k.batch.continued_by ?? []), `batch_${plan.slice(-4)}`];
      return now(k);
    },
    plan: async (id: string) => {
      const b = kept.find((x) => x.batch.plan === id)?.batch ?? kept[0].batch;
      return { id, spec_hash: "7f3a91c2e4", spec: { kind: "ask" as const, destination: { machines: ["mini", "pc"] }, items: Array.from({ length: b.counts.total }, (_, n) => ({ id: n })), method: { instruction: b.instruction, model: b.model, shape: b.shape } }, proposed_by: "owner", replaces: null, state: "approved" as const, at: b.created_at };
    },
    cancel: async (bid: string) => {
      const k = find(bid);
      const b = now(k);
      k.batch = { ...b, state: "cancelled", counts: { ...b.counts, waiting: 0, running: 0 }, ended_at: clock(), eta_s: null };
      return structuredClone(k.batch);
    },
  };
}
