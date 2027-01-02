import { describe, expect, test } from "vitest";
import type { CardComputer, PoolCard } from "./host";
import { MOCK_CARDS } from "./mockCard";
import { arcs, EDGE, members, monthsKept, path, ringKinds, roughly } from "./rings";

const pc = (id: string, kind: CardComputer["kind"], more: Partial<CardComputer> = {}): CardComputer => ({ id, kind, tier_gb: null, joined: "2026-01", left: null, ...more });
const pool = (months: PoolCard["months"], computers: CardComputer[], this_month = "2026-12"): PoolCard => ({ name: null, since_month: "2026-01", this_month, computers, memory_tier_gb: null, largest_model: null, tokens: 0, months });
const outer = (card: PoolCard) => Math.max(...arcs(card).map((a) => a.r + a.thick / 2));

describe("the rings", () => {
  test("no month used draws nothing", () => expect(arcs(pool([], []))).toEqual([]));

  test("a ring for each month, the newest outermost, and only this month's is marked", () => {
    const drawn = arcs(pool([{ month: "2026-10", work: { a: 5 } }, { month: "2026-12", work: { a: 5 } }], [pc("a", "mac")]));
    expect(drawn.map((a) => [a.ring, a.now])).toEqual([[0, false], [1, true]]);
    expect(drawn[1].r).toBeGreaterThan(drawn[0].r);
  });

  test("a month not used takes no room, and a pool not used this month has none marked", () => {
    const drawn = arcs(MOCK_CARDS.odd());
    expect(Math.max(...drawn.map((a) => a.ring))).toBe(3);
    expect(drawn.some((a) => a.now)).toBe(false);
  });

  test("a ring is divided as the work was, in the order they joined, from the top", () => {
    const drawn = arcs(pool([{ month: "2026-12", work: { b: 25, a: 75 } }], [pc("a", "mac"), pc("b", "nvidia")]));
    expect(drawn.map((a) => a.kind)).toEqual(["mac", "nvidia"]);
    expect((drawn[0].from + drawn[1].to - 1) / 2).toBeCloseTo(0);
    expect((drawn[0].to + drawn[1].from) / 2).toBeCloseTo(0.75);
  });

  test("one that did next to nothing is still seen, and no part is lost to the gaps", () => {
    for (const make of Object.values(MOCK_CARDS)) for (const a of arcs(make())) expect(a.to - a.from).toBeGreaterThan(0.004);
  });

  test("a quiet month is a quarter as thick as the busiest", () => {
    const [quiet, busy] = arcs(pool([{ month: "2026-11", work: { a: 1 } }, { month: "2026-12", work: { a: 1000 } }], [pc("a", "mac")]));
    expect(quiet.thick / busy.thick).toBeCloseTo(0.25);
  });

  test("the circle grows with the months, fills its room and never leaves it", () => {
    const even = (n: number) => pool(Array.from({ length: n }, (_, i) => ({ month: `${2017 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, "0")}`, work: { a: 10 } })), [pc("a", "mac")], "2036-12");
    expect(outer(even(1))).toBeCloseTo(18);
    expect(outer(even(3))).toBeLessThan(outer(even(6)));
    for (const n of [9, 14, 48, 120, 200]) {
      expect(outer(even(n)), String(n)).toBeLessThanOrEqual(EDGE);
      expect(outer(even(n)), String(n)).toBeGreaterThan(EDGE - 6);
    }
  });

  test("past 120 rings the oldest years are laid together, each as one", () => {
    const months = Array.from({ length: 130 }, (_, i) => ({ month: `${2026 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, "0")}`, work: { a: 10 } }));
    const drawn = arcs(pool(months, [pc("a", "mac")], "2036-10"));
    expect(drawn).toHaveLength(130 - 11);
    expect(drawn[0].thick).toBeCloseTo(drawn[1].thick);
    expect(drawn[drawn.length - 1].now).toBe(true);
  });

  test("a computer alone goes all the way round, closed", () => {
    const [a] = arcs(MOCK_CARDS.first());
    expect([a.from, a.to]).toEqual([0, 1]);
    expect(path(a)).toMatch(/Z$/);
    expect(path(a)).not.toMatch(/NaN/);
  });
});

describe("what the card says", () => {
  test("the colours: each kind drawn once, a card's memory only where all of that kind are alike", () => {
    expect(ringKinds(MOCK_CARDS.nine())).toEqual([{ kind: "mac", tier: null }, { kind: "nvidia", tier: 12 }, { kind: "cpu", tier: null }]);
    const two = pool([{ month: "2026-12", work: { a: 1, b: 1 } }], [pc("a", "nvidia", { tier_gb: 8 }), pc("b", "nvidia", { tier_gb: 24 }), pc("c", "cpu")]);
    expect(ringKinds(two)).toEqual([{ kind: "nvidia", tier: null }]);
  });

  test("a computer that has not said what it is is drawn, and nothing is said of it", () => {
    const card = pool([{ month: "2026-12", work: { a: 1 } }], [pc("a", null)]);
    expect(arcs(card).map((a) => a.kind)).toEqual(["cpu"]);
    expect(ringKinds(card)).toEqual([]);
  });

  test("a computer that left is no member, though its part of the rings stays", () => {
    const card = MOCK_CARDS.nine();
    expect(members(card).map((c) => c.kind)).toEqual(["mac", "nvidia"]);
    expect(arcs(card).some((a) => a.kind === "cpu")).toBe(true);
  });

  test("the months kept count the first and this one", () => {
    const kept = (since_month: string) => monthsKept({ ...MOCK_CARDS.nine(), since_month });
    expect([kept("2025-11"), kept("2026-12"), kept("2027-01")]).toEqual([14, 1, 1]); // the last: a clock set back
  });

  test("a large number as each language says it", () => {
    expect(roughly(12000000, "zh-Hant")).toEqual({ n: "1,200", unit: "large" });
    expect(roughly(340000000, "ja")).toEqual({ n: "3.4", unit: "huge" });
    expect(roughly(12000000, "en")).toEqual({ n: "12", unit: "large" });
    expect(roughly(84000, "en")).toEqual({ n: "84,000", unit: "one" });
    expect(roughly(8400, "zh-Hans")).toEqual({ n: "8,400", unit: "one" });
  });
});
