// The pool's card as a picture, 1200 by 630, drawn in the browser and kept by whoever saves it: nothing is sent. The
// measures are the card's own on the page (.pool-card in styles.css), where 1cqw is a hundredth of its inner width.
import type { RingKind } from "./host";
import { lettersHere } from "./letters";
import { EDGE, type Arc } from "./rings";
import { dated, saveFile } from "./saveFile";

export interface CardWords {
  name: string;
  level: string;
  rows: [string, string][];
}
export interface CardLook {
  ground: string;
  ink: string;
  muted: string;
  accent: string;
  font: string;
  kinds: Record<RingKind, string>;
  now: Record<RingKind, number>; // how much of the accent each kind takes this month
}

export const WIDTH = 1200;
export const HEIGHT = 630;
const PAD = WIDTH * 0.052;
const INNER = WIDTH - 2 * PAD;
const CQW = INNER / 100;
const LEFT = ((INNER * 0.94) * 5) / 11;
const RADIUS = 23 * CQW;

// How large a name is set, in cqw: a long one smaller, so that the longest (40 letters) still leaves room for the rest.
export function nameSize(name: string): number {
  const wide = [...name].reduce((w, c) => w + (c.codePointAt(0)! >= 0x2e80 ? 1 : 0.55), 0);
  return wide <= 14 ? 6 : wide <= 26 ? 4.4 : 3.6;
}

// Lines no wider than `room`: between words, between any two Chinese or Japanese letters (never before a mark that ends
// a phrase), and inside a word only where it alone is too wide.
export function lines(text: string, room: number, measure: (s: string) => number): string[] {
  const pieces = text.match(/[\u2e80-\uffff][\u3001\u3002\uff01\uff09\uff0c\uff1a\uff1b\uff1f\u300d\u300f]*|[^\s\u2e80-\uffff]+|\s+/gu) ?? [];
  const out: string[] = [];
  let line = "";
  for (const piece of pieces) {
    if (measure((line + piece).trimEnd()) <= room) {
      line += piece;
      continue;
    }
    if (line.trim()) out.push(line.trim());
    line = "";
    for (const c of piece.trimStart()) {
      if (line && measure(line + c) > room) {
        out.push(line);
        line = "";
      }
      line += c;
    }
  }
  if (line.trim()) out.push(line.trim());
  return out;
}

export function draw(ctx: CanvasRenderingContext2D, words: CardWords, arcs: Arc[], look: CardLook) {
  ctx.fillStyle = look.ground;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);
  const set = (size: number, weight: number, tight = 0) => {
    ctx.font = `${weight} ${size}px ${look.font}`;
    ctx.letterSpacing = `${tight * size}px`;
  };
  const width = (s: string) => ctx.measureText(s).width;
  // Words in a line `high` tall whose top is at `top`, set as a browser sets them: the font's own height in its middle.
  const put = (s: string, x: number, top: number, high: number) => {
    const m = ctx.measureText(s);
    ctx.fillText(s, x, top + (high + m.fontBoundingBoxAscent - m.fontBoundingBoxDescent) / 2);
  };

  ctx.fillStyle = look.ink;
  const size = nameSize(words.name) * CQW;
  set(size, 700, -0.02);
  let top = PAD;
  for (const line of lines(words.name, LEFT, width)) {
    put(line, PAD, top, size * 1.15);
    top += size * 1.15;
  }
  set(2.4 * CQW, 400);
  put(words.level, PAD, top + 1.2 * CQW, 2.4 * CQW * 1.5);

  // The rows stand on the card's lower edge, so they are measured first.
  const row = 2 * CQW * 1.5, between = 1.6 * CQW;
  set(2 * CQW, 400);
  const column = Math.max(0, ...words.rows.map(([label]) => width(label))) + 2 * CQW;
  set(2 * CQW, 500);
  const said = words.rows.map(([label, value]) => ({ label, value: lines(value, LEFT - column, width) }));
  top = HEIGHT - PAD - said.reduce((h, r) => h + r.value.length * row, 0) - between * Math.max(0, said.length - 1);
  for (const { label, value } of said) {
    set(2 * CQW, 400);
    ctx.fillStyle = look.muted;
    put(label, PAD, top, row);
    set(2 * CQW, 500);
    ctx.fillStyle = look.ink;
    for (const line of value) {
      put(line, PAD + column, top, row);
      top += row;
    }
    top += between;
  }

  const unit = RADIUS / EDGE;
  for (const a of arcs) {
    ctx.beginPath();
    ctx.arc(WIDTH - PAD - RADIUS, HEIGHT / 2, a.r * unit, (a.from - 0.25) * 2 * Math.PI, (a.to - 0.25) * 2 * Math.PI);
    ctx.lineWidth = a.thick * unit;
    ctx.strokeStyle = a.now ? look.accent : look.kinds[a.kind];
    ctx.globalAlpha = a.now ? look.now[a.kind] : 1;
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  ctx.fillStyle = look.ink;
  set(2.2 * CQW, 600);
  put("Fjotur", WIDTH * 0.968 - width("Fjotur"), HEIGHT - WIDTH * 0.046 * (HEIGHT / WIDTH) - 2.2 * CQW, 2.2 * CQW);
}

export async function save(words: CardWords, arcs: Arc[], look: CardLook) {
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [WIDTH, HEIGHT];
  // In the page while it is drawn on, unseen: a canvas outside it does not know the page's language, and Japanese words
  // would be drawn with the shapes of Chinese letters and commas.
  Object.assign(canvas.style, { position: "fixed", left: "-9999px" });
  canvas.ariaHidden = "true";
  document.body.append(canvas);
  let png: Blob | null;
  try {
    // A canvas does not wait for the page's own letters as an element does. One that cannot be had is drawn with the next.
    await lettersHere(document.fonts, look.font, 10_000);
    draw(canvas.getContext("2d")!, words, arcs, look);
    png = await new Promise((done) => canvas.toBlob(done, "image/png"));
  } finally {
    canvas.remove();
  }
  if (!png) throw new Error("the browser made no picture");
  saveFile(png, dated("card", "png"));
}
