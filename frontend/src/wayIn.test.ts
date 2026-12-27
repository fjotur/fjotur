import { expect, test } from "vitest";
import { keptToken, takeToken, tokenIn } from "./wayIn";

const store = () => {
  const kept: Record<string, string> = {};
  return { getItem: (k: string) => kept[k] ?? null, setItem: (k: string, v: string) => void (kept[k] = v) };
};
const past = () => {
  const said: string[] = [];
  return { said, replaceState: (_: unknown, __: string, to?: string | URL | null) => void said.push(String(to)) };
};

test("the token an address brings is kept and gone from the address", () => {
  const kept = store(), history = past();
  expect(takeToken({ hash: "#token=ab_C-1", pathname: "/", search: "" }, history, kept)).toBe("ab_C-1");
  expect(history.said).toEqual(["/"]);
  expect(takeToken({ hash: "#/chat", pathname: "/", search: "" }, history, kept)).toBe("ab_C-1"); // opened again without one
  expect(history.said).toEqual(["/"]); // a screen's address is left as it is
  expect(takeToken({ hash: "#token=new", pathname: "/", search: "" }, history, kept)).toBe("new");
  expect(keptToken(kept)).toBe("new");
});

test("a browser that was never let in has none, and a screen is not taken for one", () => {
  expect(takeToken({ hash: "", pathname: "/", search: "" }, past(), store())).toBe("");
  expect(["#/overview", "#token=", "#token=a b", "#/chat?token=x"].map(tokenIn)).toEqual([null, null, null, null]);
});
