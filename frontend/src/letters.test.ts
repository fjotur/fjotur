import { expect, test, vi } from "vitest";
import { lettersHere, WEIGHTS } from "./letters";

test("the page waits for its letters in every weight, and one that cannot be had holds nothing up", async () => {
  const asked: string[] = [];
  await lettersHere({ load: (font) => { asked.push(font); return font.startsWith("700") ? Promise.reject(new Error("gone")) : Promise.resolve([]); } }, "Geist");
  expect(asked).toEqual(WEIGHTS.map((weight) => `${weight} 16px Geist`));
});

test("letters that never come are waited for only so long", async () => {
  vi.useFakeTimers();
  let drawn = false;
  const waited = lettersHere({ load: () => new Promise(() => {}) }, "Geist", 1000).then(() => { drawn = true; });
  await vi.advanceTimersByTimeAsync(999);
  expect(drawn).toBe(false);
  await vi.advanceTimersByTimeAsync(1);
  await waited;
  expect(drawn).toBe(true);
  vi.useRealTimers();
});
