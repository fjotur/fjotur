// The pool's year rings (docs/progression.md): one ring for every month the pool was used, the newest outermost, divided
// by what each computer did. Worked out here as arcs, so the page and the saved picture draw the same rings.
import type { CardComputer, PoolCard, RingKind } from "./host";

export const EDGE = 100; // the radius the rings may fill
const HEART = 9; // the empty middle
const YOUNG = 9; // a ring is this thick on average at most, so a young pool is a small circle
export const FIRST = HEART + YOUNG; // how far the first ring reaches
const MOST = 120; // rings; past this the oldest months are laid together by the year
const LEAST_SHARE = 0.01; // a computer that did little is still seen
const LEAST_MONTH = 0.25; // of the busiest month: a quiet month is still seen

export interface Arc {
  kind: RingKind;
  now: boolean; // this month's
  ring: number; // 0 innermost
  r: number; // the middle of its thickness
  thick: number;
  from: number; // in turns, clockwise from the top
  to: number;
}

const sum = (list: number[]) => list.reduce((a, b) => a + b, 0);

interface Ring {
  now: boolean;
  total: number;
  parts: { kind: RingKind; work: number }[];
}

// Years laid together, the oldest first, until there are few enough rings. A year is as thick as its months were on
// average: a ring of its own, not twelve.
function byYear(months: PoolCard["months"], thisMonth: string): PoolCard["months"] {
  let rings = months;
  while (rings.length > MOST) {
    const first = rings.find((m) => m.month.length > 4);
    const year = first?.month.slice(0, 4);
    if (!year || year === thisMonth.slice(0, 4)) return rings;
    const same = rings.filter((m) => m.month.startsWith(year));
    const work: Record<string, number> = {};
    for (const m of same) for (const [id, w] of Object.entries(m.work)) work[id] = (work[id] ?? 0) + w / same.length;
    rings = rings.flatMap((m) => (m === same[0] ? [{ month: year, work }] : same.includes(m) ? [] : [m]));
  }
  return rings;
}

function ringsOf(card: PoolCard): Ring[] {
  return byYear(card.months, card.this_month).map((m) => {
    const parts = card.computers.filter((c) => (m.work[c.id] ?? 0) > 0).map((c) => ({ kind: c.kind ?? "cpu", work: m.work[c.id] }));
    return { now: m.month === card.this_month, total: sum(parts.map((p) => p.work)), parts };
  }).filter((r) => r.total > 0);
}

export function arcs(card: PoolCard): Arc[] {
  const rings = ringsOf(card);
  if (!rings.length) return [];
  const gap = Math.min(1.6, 40 / rings.length);
  const least = Math.max(...rings.map((r) => r.total)) * LEAST_MONTH;
  const weights = rings.map((r) => Math.max(r.total, least));
  const all = sum(weights);
  const scale = Math.min((EDGE - HEART - gap * rings.length) / all, (YOUNG * rings.length) / all);
  const out: Arc[] = [];
  let inner = HEART;
  rings.forEach((ring, n) => {
    const thick = weights[n] * scale;
    const r = inner + thick / 2;
    inner += thick + gap;
    if (ring.parts.length === 1) return out.push({ kind: ring.parts[0].kind, now: ring.now, ring: n, r, thick, from: 0, to: 1 });
    const seen = ring.parts.map((p) => Math.max(p.work / ring.total, LEAST_SHARE));
    const shares = seen.map((s) => s / sum(seen));
    // Never more than half of the smallest part, which near the middle would otherwise be all gap.
    const space = Math.min(gap / (2 * Math.PI * r), Math.min(...shares) / 2);
    let from = 0;
    ring.parts.forEach((p, k) => {
      out.push({ kind: p.kind, now: ring.now, ring: n, r, thick, from: from + space / 2, to: from + shares[k] - space / 2 });
      from += shares[k];
    });
  });
  return out;
}

// An arc as an SVG path. In two halves, since one arc cannot go all the way round.
export function path({ r, from, to }: Arc): string {
  const at = (turn: number) => `${(r * Math.sin(turn * 2 * Math.PI)).toFixed(3)} ${(-r * Math.cos(turn * 2 * Math.PI)).toFixed(3)}`;
  const half = `A ${r.toFixed(3)} ${r.toFixed(3)} 0 0 1`;
  return `M ${at(from)} ${half} ${at((from + to) / 2)} ${half} ${at(to)}${from === 0 && to === 1 ? " Z" : ""}`;
}

// What the colours stand for: each kind the rings show, with how much memory where its computers are all of one size.
export function ringKinds(card: PoolCard): { kind: RingKind; tier: number | null }[] {
  const drawn = card.computers.filter((c) => card.months.some((m) => (m.work[c.id] ?? 0) > 0));
  const kinds = [...new Set(drawn.flatMap((c) => c.kind ?? []))];
  return kinds.map((kind) => {
    const tiers = new Set(drawn.filter((c) => c.kind === kind).map((c) => c.tier_gb));
    return { kind, tier: (kind === "nvidia" || kind === "amd") && tiers.size === 1 ? [...tiers][0] : null };
  });
}

export const members = (card: PoolCard): CardComputer[] => card.computers.filter((c) => c.left === null);

// How long the pool has been kept, its first month and this one both counted, as its rings are.
export function monthsKept({ since_month, this_month }: PoolCard): number {
  const count = (m: string) => Number(m.slice(0, 4)) * 12 + Number(m.slice(5));
  return Math.max(1, count(this_month) - count(since_month) + 1);
}

// A large number as people say it: 1,200 萬 in Chinese and Japanese, 12 million in English.
export function roughly(n: number, lang: string): { n: string; unit: "one" | "large" | "huge" } {
  const [large, huge] = lang.startsWith("en") ? [1e6, 1e9] : [1e4, 1e8];
  const [by, unit] = n >= huge ? [huge, "huge" as const] : n >= large ? [large, "large" as const] : [1, "one" as const];
  return { n: new Intl.NumberFormat(lang, { maximumSignificantDigits: 2 }).format(n / by), unit };
}
