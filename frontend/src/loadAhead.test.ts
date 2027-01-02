import { expect, test } from "vitest";
import { hostApi } from "./api";
import { loadsAhead } from "./loadAhead";
import chat from "./pages/Chat.tsx?raw";
import type { WarmthView } from "./view";

const at = (state: WarmthView["state"]): WarmthView => ({ state, progress: null, etaS: null, coldInS: null, idleAfterS: 900, devices: {} });

test("starting to type loads the model once, and only where it is let go", () => {
  let now = 0;
  const asked: string[] = [];
  const typed = loadsAhead(async (m) => asked.push(m), () => now);
  typed("m", at("warm"));
  typed("m", at("warming"));
  typed("m", null);
  typed("", at("cold"));
  expect(asked).toEqual([]);
  for (let i = 0; i < 20; i += 1) typed("m", at("cold"));
  typed("n", at("cold"));
  expect(asked).toEqual(["m", "n"]);
  now = 61_000;
  typed("m", at("cold"));
  expect(asked).toEqual(["m", "n", "m"]);
});

test("a machine that cannot load it ahead says nothing to whoever types", async () => {
  const typed = loadsAhead(async () => { throw new Error("no"); });
  typed("m", at("cold"));
  await new Promise((r) => setTimeout(r, 0)); // (a promise left unhandled would fail the run)
});

test("nothing but the model's name leaves the page before the message is sent", async () => {
  const sent: string[] = [];
  const fetchImpl = (async (url: string, init: RequestInit) => {
    sent.push(`${init.method} ${url} ${init.body}`);
    return new Response(JSON.stringify({ model: "m", state: "warming" }), { status: 202, headers: { "Content-Type": "application/json" } });
  }) as unknown as typeof fetch;
  await hostApi({ token: "t", fetchImpl }).loadAhead("m");
  expect(sent).toEqual(['POST /v1/models/load {"model":"m"}']);
  // The box itself: what it does as one types is given the model alone, never the event nor the words.
  const box = /<input id="msg"[\s\S]*?\/>/.exec(chat)![0];
  expect(box.match(/on[A-Z]\w+=/g)).toEqual(["onInput="]);
  expect(box).toContain("onInput={() => typing(chosen, current?.warmth ?? null)}");
});
