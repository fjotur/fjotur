// Made-up cards, for looking at the rings of pools of every age (?mock&card=first and so on). Work in thousands.
import type { CardComputer, DeviceKind, PoolCard, PoolRecord, RecordEvent } from "./host";

const mac: CardComputer = { id: "a", kind: "mac", tier_gb: 32, joined: "", left: null };
const nvidia: CardComputer = { id: "b", kind: "nvidia", tier_gb: 12, joined: "", left: null };
const cpu: CardComputer = { id: "c", kind: "cpu", tier_gb: 16, joined: "", left: null };

function monthsFrom(first: string, count: number): string[] {
  const [y, m] = first.split("-").map(Number);
  return Array.from({ length: count }, (_, i) => `${y + Math.floor((m - 1 + i) / 12)}-${String(((m - 1 + i) % 12) + 1).padStart(2, "0")}`);
}

function card(first: string, work: number[][], computers: CardComputer[], said: Partial<PoolCard>): PoolCard {
  const names = monthsFrom(first, work.length);
  const months = names.map((month, i) => ({ month, work: Object.fromEntries(work[i].flatMap((w, k) => (w ? [[computers[k].id, w * 1000]] : []))) }));
  const at = (k: number) => names[work.findIndex((w) => w[k] > 0)] ?? first;
  return {
    name: null, since_month: first, this_month: names[names.length - 1], computers: computers.map((c, k) => ({ ...c, joined: at(k) })), memory_tier_gb: 32,
    largest_model: "Qwen/Qwen2.5-1.5B-Instruct", tokens: 0, months: months.filter((m) => Object.keys(m.work).length), ...said,
  };
}

// A month's work that rises and falls without anyone rolling dice: the same card every time.
const wave = (n: number, least: number, most: number) => Math.round(least + ((most - least) * (1 + Math.sin(n * 1.7) * 0.6 + Math.sin(n * 0.61) * 0.4)) / 2);

export const MOCK_CARDS: Record<string, () => PoolCard> = {
  first: () => card("2026-12", [[14]], [mac], { tokens: 8400 }),
  three: () => card("2026-10", [[14], [31], [22]], [mac], { name: "書房", tokens: 260000, largest_model: "Qwen/Qwen2.5-14B-Instruct" }),
  nine: () => card("2026-04", [[16, 0, 0], [21, 0, 0], [18, 12, 0], [24, 26, 8], [22, 30, 12], [15, 18, 9], [26, 38, 11], [30, 44, 0], [19, 27, 0]],
    [mac, nvidia, { ...cpu, left: "2026-10" }], { name: "深夜食堂", memory_tier_gb: 32, tokens: 4300000, largest_model: "Qwen/Qwen4-35B-A3B" }),
  design: () => card("2025-11", [[14, 0, 0], [22, 0, 0], [18, 10, 0], [20, 16, 6], [24, 22, 10], [16, 14, 8], [26, 30, 14], [22, 34, 16], [30, 36, 18], [20, 24, 12], [26, 38, 16], [28, 44, 10], [34, 50, 0], [24, 36, 0]],
    [mac, nvidia, { ...cpu, left: "2026-11" }], { name: "深夜食堂", memory_tier_gb: 32, tokens: 12000000, largest_model: "Qwen/Qwen4-35B-A3B" }),
  years: () => card("2023-01", Array.from({ length: 48 }, (_, n) => [n < 31 ? wave(n, 10, 34) : 0, n >= 5 && n < 40 ? wave(n + 3, 6, 30) : 0, n >= 9 ? wave(n + 7, 14, 60) : 0, n >= 30 ? wave(n + 1, 18, 44) : 0, n >= 38 ? wave(n + 5, 20, 52) : 0]),
    [{ ...mac, left: "2025-08" }, { ...cpu, left: "2026-05" }, { ...nvidia, id: "n" }, { ...mac, id: "m2", tier_gb: 64 }, { ...nvidia, id: "d", kind: "amd", tier_gb: 24 }],
    { name: "山腳下的運算池", memory_tier_gb: 100, tokens: 340000000, largest_model: "Qwen/Qwen3.5-122B-A10B" }),
  // Set up and not used yet.
  none: () => ({ ...card("2026-12", [[1]], [mac], { largest_model: null }), months: [] }),
  // Many alike, one that did next to nothing, a month not used, and nothing yet this month.
  odd: () => ({ ...card("2026-05", [[20, 0, 0, 0], [22, 18, 0, 0], [0, 0, 0, 0], [24, 26, 0.05, 21], [18, 30, 0.02, 25]],
    [mac, { ...mac, id: "a2" }, cpu, { ...mac, id: "a3", tier_gb: 64 }], { name: "The Long Room Above the Workshop, Est. 2026", memory_tier_gb: 100, tokens: 1500000 }), this_month: "2026-12" }),
};

// The level each would have come to, by the milestones it reached (docs/progression.md).
const LEVELS: Record<string, PoolRecord["level"]> = {
  none: { level: 1, reached: 1, from: 1, next: 2 }, first: { level: 2, reached: 2, from: 2, next: 3 }, three: { level: 4, reached: 6, from: 5, next: 7 }, odd: { level: 8, reached: 11, from: 11, next: 12 },
  nine: { level: 11, reached: 17, from: 17, next: 20 }, design: { level: 12, reached: 20, from: 20, next: 23 }, years: { level: 14, reached: 28, from: 26, next: 29 },
};

// The rest of the record, made to agree with its card.
export function withCard(record: PoolRecord, name: string): { record: PoolRecord; card: PoolCard | null } {
  const made = MOCK_CARDS[name]?.();
  if (!made) return { record, card: null };
  const at = (month: string, day = 3) => new Date(Number(month.slice(0, 4)), Number(month.slice(5)) - 1, day).getTime() / 1000;
  const apart = (a: string, b: string) => (Number(b.slice(0, 4)) - Number(a.slice(0, 4))) * 12 + Number(b.slice(5)) - Number(a.slice(5)) + 1;
  const kinds: PoolRecord["kinds"] = {};
  const events: RecordEvent[] = [{ at: at(made.since_month, 1), code: "installed" }];
  for (const c of made.computers) {
    const kind: DeviceKind = c.kind === "mac" || c.kind === "nvidia" ? c.kind : "cpu";
    kinds[kind] = (kinds[kind] ?? 0) + 1;
    events.push({ at: at(c.joined), code: "machine_joined", kind });
    if (c.left) events.push({ at: at(c.left), code: "machine_left", kind, months: apart(c.joined, c.left) });
  }
  const badges = made.computers.length < 2 ? [] : record.badges;
  return { card: made, record: { ...record, since: at(made.since_month, 1), level: LEVELS[name], kinds, badges, events, tokens_written: made.tokens } };
}
