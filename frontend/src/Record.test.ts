// The record screen with the pool's card, drawn whole from made-up pools, and the picture saved from it.
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, test } from "vitest";
import kept from "../public/mock/record.json";
import type { Api } from "./api";
import { draw, HEIGHT, lines, nameSize, WIDTH, type CardLook } from "./cardPicture";
import { ApiProvider } from "./data";
import type { PoolCard, PoolRecord, RecordLook } from "./host";
import i18n, { startI18n } from "./i18n";
import { MOCK_CARDS, withCard } from "./mockCard";
import { Look } from "./pages/Backup";
import { cardWords } from "./pages/PoolCard";
import { RecordScreen } from "./pages/Record";
import { arcs } from "./rings";
import { dated } from "./saveFile";

const plain = kept as unknown as PoolRecord;
const page = ({ record, card }: { record: PoolRecord; card: PoolCard | null }) => {
  const client = new QueryClient();
  client.setQueryData(["record"], record);
  client.setQueryData(["record", "card"], card);
  return renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(ApiProvider, { api: {} as Api, children: createElement(RecordScreen) }))).replace(/<!-- -->/g, "");
};
const words = (name: string, lang: string) => {
  const { record, card } = withCard(plain, name);
  return cardWords(i18n.getFixedT(lang), lang, record.level.level, card!);
};

beforeEach(async () => { await startI18n("zh-Hant"); });

describe("the card on the record screen", () => {
  test("a host that keeps no months has the level as before, and no card", () => {
    const html = page(withCard(plain, "no"));
    expect(html).toContain('class="ring"');
    expect(html).not.toContain("pool-card");
  });

  test("the card takes the level's place, with a ring's parts drawn and nothing saved or sent by itself", () => {
    const html = page(withCard(plain, "nine"));
    expect(html).not.toContain('class="ring"');
    expect(html.match(/<path d="M [^"]* A /g)).toHaveLength(arcs(MOCK_CARDS.nine()).length);
    expect(html).toContain("再 3 個里程碑升到第 12 級");
    expect(html).toContain("電腦退役");
  });

  test("a pool not used yet has the place of its first ring, and nothing to save", () => {
    const html = page(withCard(plain, "none"));
    expect(html).toContain("我的運算池");
    expect(html).toContain('class="to-come"');
    expect(html).not.toContain("<path d=\"M ");
    expect(html).not.toContain("存成圖片");
    expect(page(withCard(plain, "first"))).toContain("存成圖片");
    expect(words("none", "zh-Hant").rows.map(([label]) => label)).toEqual(["成員"]);
  });

  test("what it says, in each language", () => {
    expect(words("design", "zh-Hant")).toEqual({ name: "深夜食堂", level: "第 12 級", rows: [["成員", "2 台電腦，合起來 32 GB 級"], ["跑過最大", "Qwen4-35B-A3B"], ["寫過", "約 1,200 萬個 token"], ["養了", "1 年 2 個月"]] });
    expect(words("design", "en").rows.map(([, said]) => said)).toEqual(["2 computers, 32+ GB", "Qwen4-35B-A3B", "about 12 million tokens", "1 year 2 months"]);
    expect(words("first", "en").rows.map(([, said]) => said)).toEqual(["1 computer, 32+ GB", "Qwen2.5-1.5B", "about 8,400 tokens", "1 month"]);
    expect(words("design", "ja").rows.map(([, said]) => said)).toEqual(["パソコン 2 台、合計 32 GB 級", "Qwen4-35B-A3B", "約 1,200 万トークン", "1 年 2 か月"]);
  });
});

test("how long a pool has been kept, in years from the twelfth month", () => {
  const kept = (since_month: string, lang: string) => {
    return cardWords(i18n.getFixedT(lang), lang, 1, { ...withCard(plain, "nine").card!, since_month }).rows.at(-1)![1];
  };
  const since = ["2026-12", "2026-02", "2026-01", "2025-12", "2025-10", "2023-01"];
  expect(since.map((m) => kept(m, "zh-Hant"))).toEqual(["1 個月", "11 個月", "1 年", "1 年 1 個月", "1 年 3 個月", "4 年"]);
  expect(since.map((m) => kept(m, "en"))).toEqual(["1 month", "11 months", "1 year", "1 year 1 month", "1 year 3 months", "4 years"]);
  expect(since.map((m) => kept(m, "ja"))).toEqual(["1 か月", "11 か月", "1 年", "1 年 1 か月", "1 年 3 か月", "4 年"]);
  expect(since.map((m) => kept(m, "zh-Hans"))).toEqual(["1 个月", "11 个月", "1 年", "1 年 1 个月", "1 年 3 个月", "4 年"]);
});

describe("the saved picture", () => {
  // Every letter as wide as it is high, or half as wide; what is written and where is kept.
  const canvas = () => {
    const written: { text: string; x: number; y: number; wide: number; size: number }[] = [];
    const strokes: string[] = [];
    let size = 0;
    const width = (s: string) => [...s].reduce((w, c) => w + (c >= "\u2e80" ? 1 : 0.55) * size, 0);
    const ctx = {
      set font(f: string) { size = Number(f.match(/([\d.]+)px/)![1]); },
      letterSpacing: "", fillStyle: "", strokeStyle: "", lineWidth: 0, globalAlpha: 1,
      measureText: (s: string) => ({ width: width(s), fontBoundingBoxAscent: size * 0.9, fontBoundingBoxDescent: size * 0.2 }),
      fillText: (text: string, x: number, y: number) => written.push({ text, x, y, wide: width(text), size }),
      fillRect() {}, beginPath() {}, arc() {}, stroke(this: { strokeStyle: string }) { strokes.push(this.strokeStyle); },
    };
    return { ctx: ctx as unknown as CanvasRenderingContext2D, written, strokes };
  };
  const look: CardLook = { ground: "g", ink: "i", muted: "m", accent: "now", font: "f", kinds: { mac: "mac", nvidia: "nvidia", amd: "amd", cpu: "cpu" }, now: { mac: 1, nvidia: 0.5, amd: 0.4, cpu: 0.3 } };

  test("it says what the card says, keeps off the rings and inside its edges, whatever the name's length", () => {
    for (const name of ["家", "深夜食堂", "一二三四五六七八九十".repeat(4), "W".repeat(40), "The Long Room Above the Workshop, 2026"]) {
      const { ctx, written } = canvas();
      const said = { ...words("years", "en"), name };
      draw(ctx, said, arcs(MOCK_CARDS.years()), look);
      expect(written.map((w) => w.text).join("").replace(/\s/g, "")).toBe([name, said.level, ...said.rows.flat(), "Fjotur"].join("").replace(/\s/g, ""));
      const left = written.slice(0, -1);
      for (const w of left) expect(w.x + w.wide, w.text).toBeLessThan(WIDTH / 2);
      for (const w of written) expect(w.y, w.text).toBeLessThan(HEIGHT - 24);
      // The name and the level stay above the rows.
      const level = left.findIndex((w) => w.text === said.level);
      expect(left[level + 1].y - left[level].y, name).toBeGreaterThan(left[level].size);
    }
  });

  test("this month's ring is the accent, the others the colour of their kind", () => {
    const { ctx, strokes } = canvas();
    draw(ctx, words("nine", "en"), arcs(MOCK_CARDS.nine()), look);
    expect(strokes.slice(-3)).toEqual(["nvidia", "now", "now"]);
    expect(new Set(strokes)).toEqual(new Set(["mac", "nvidia", "cpu", "now"]));
  });

  test("lines break between words, between Chinese letters and never before a comma", () => {
    const wide = (s: string) => [...s].length;
    expect(lines("one two three", 7, wide)).toEqual(["one two", "three"]);
    expect(lines("一二三，四五", 3, wide)).toEqual(["一二", "三，四", "五"]);
    expect(lines("abcdefgh", 3, wide)).toEqual(["abc", "def", "gh"]);
  });

  test("a long name is set smaller", () => expect(["深夜食堂", "一".repeat(20), "一".repeat(40)].map(nameSize)).toEqual([6, 4.4, 3.6]));

  test("a saved file is named by what it is and the day", () => expect(dated("card", "png", new Date(2026, 0, 5))).toBe("fjotur-card-2026-01-05.png"));
});

describe("taking the record along", () => {
  const look = (name: string | null): RecordLook => {
    const nine = withCard(plain, "nine"), three = withCard(plain, "three");
    return { saved_at: new Date(2026, 11, 20).getTime() / 1000, found: { card: { ...nine.card!, name }, level: nine.record.level }, after: { card: three.card!, level: three.record.level }, adds: true };
  };
  const drawn = (name: string | null) => renderToStaticMarkup(createElement(Look, { look: look(name) }));

  test("what is in the file stands beside what the record becomes, and the day it was saved", () => {
    const cells = [...drawn("深夜食堂").matchAll(/<t[dh][^>]*>(.*?)<\/t[dh]>/g)].map(([, c]) => c).join("|");
    expect(cells).toContain("名字|深夜食堂|書房|養了|9 個月|3 個月|里程碑|17|6|等級|第 11 級|第 4 級");
    expect(drawn("深夜食堂")).toContain("2026年12月20日");
  });

  test("a name out of a file is words alone, in no attribute", () => {
    const html = drawn('"><img src=x onerror=alert(1)>');
    expect(html).not.toContain("<img");
    for (const [tag] of html.matchAll(/<[^>]*>/g)) expect(tag).not.toContain("onerror");
  });

  test("offered under the record only where the host keeps months; to be saved, there has to be something", () => {
    expect(page(withCard(plain, "no"))).not.toContain("換第一台電腦");
    expect(page(withCard(plain, "nine"))).toContain("存下紀錄");
    expect(page(withCard(plain, "none"))).not.toContain("存下紀錄");
    expect(page(withCard(plain, "none"))).toContain("放回紀錄");
    const nine = withCard(plain, "nine");
    expect(page(nine)).not.toContain("上次");
    expect(page({ ...nine, card: { ...nine.card!, backup_saved: "2026-12" } })).toContain("上次：2026年12月");
  });
});
