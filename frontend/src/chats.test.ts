import { describe, expect, test } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MOST_CHATS, asStopped, joined, listed, memoryChats, removedElsewhere, sentBack, storageChats, titleOf, toSave, type Conversation, type Known } from "./chats";
import Markdown from "./Markdown";

function fakeStorage(room = Infinity): Storage {
  const kept = new Map<string, string>();
  return {
    getItem: (k) => kept.get(k) ?? null,
    setItem: (k, v) => {
      if (v.length > room) throw new DOMException("full", "QuotaExceededError");
      kept.set(k, v);
    },
    removeItem: (k) => void kept.delete(k),
    clear: () => kept.clear(),
    key: () => null,
    get length() { return kept.size; },
  };
}

const chat = (id: string, at: number, text = "hi"): Conversation => ({ id, model: "m", at, messages: [{ role: "user", content: text }, { role: "assistant", content: "ok" }] });

describe("kept chats", () => {
  test("come back newest first", () => {
    const s = storageChats(fakeStorage());
    s.save([chat("a", 1), chat("b", 3), chat("c", 2)]);
    expect(s.load().map((c) => c.id)).toEqual(["b", "c", "a"]);
  });
  test("at most MOST_CHATS are kept", () => {
    const s = storageChats(fakeStorage());
    s.save(Array.from({ length: MOST_CHATS + 5 }, (_, i) => chat(`c${i}`, i)));
    const back = s.load();
    expect(back.length).toBe(MOST_CHATS);
    expect(back[0].id).toBe(`c${MOST_CHATS + 4}`);
  });
  test("a full storage drops the oldest until the rest fit, and never throws", () => {
    const one = JSON.stringify({ v: 1, chats: [chat("x", 1, "q".repeat(100))] }).length;
    const s = storageChats(fakeStorage(one * 2));
    s.save([1, 2, 3, 4].map((i) => chat(`c${i}`, i, "q".repeat(100))));
    const back = s.load().map((c) => c.id);
    expect(back[0]).toBe("c4");
    expect(back.length).toBeLessThan(4);
    const tiny = storageChats(fakeStorage(10));
    expect(() => tiny.save([chat("a", 1)])).not.toThrow();
    expect(tiny.load()).toEqual([]);
  });
  test("a shape it does not know, or broken text, reads as none", () => {
    const st = fakeStorage();
    st.setItem("fjotur.chats", JSON.stringify({ v: 99, chats: [chat("a", 1)] }));
    expect(storageChats(st).load()).toEqual([]);
    st.setItem("fjotur.chats", "{not json");
    expect(storageChats(st).load()).toEqual([]);
  });
  test("memory keeps its own copy", () => {
    const s = memoryChats();
    const list = [chat("a", 1)];
    s.save(list);
    list[0].messages.push({ role: "user", content: "later" });
    expect(s.load()[0].messages.length).toBe(2);
  });
});

describe("a conversation", () => {
  test("is listed by its first question on one line", () => {
    expect(titleOf(chat("a", 1, "  why is\nthe sky blue?  "))).toBe("why is the sky blue?");
    expect(titleOf(chat("a", 1, "x".repeat(60)), 10)).toBe("xxxxxxxxx…");
  });
  test("sends back questions and answers, not failures or empty replies", () => {
    const back = sentBack([
      { role: "user", content: "q1" },
      { role: "assistant", content: "", failed: { key: "notAllowed" } },
      { role: "user", content: "q2" },
      { role: "assistant", content: "a2" },
      { role: "user", content: "q3" },
      { role: "assistant", content: "" },
    ], (m) => m.content);
    expect(back).toEqual([{ role: "user", content: "q1" }, { role: "user", content: "q2" }, { role: "assistant", content: "a2" }, { role: "user", content: "q3" }]);
  });
});

describe("an answer's Markdown", () => {
  const html = (text: string) => renderToStaticMarkup(createElement(Markdown, { text }));
  test("draws code, lists and tables", () => {
    const out = html("**b**\n\n- one\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```python\nprint(1)\n```");
    expect(out).toContain("<strong>b</strong>");
    expect(out).toContain("<li>one</li>");
    expect(out).toContain("<table>");
    expect(out).toContain('class="hljs language-python"');
  });
  test("loads no image and draws no raw HTML", () => {
    const out = html('![a cat](http://example.com/cat.png)\n\n<img src="http://example.com/x.png"><script>alert(1)</script>');
    expect(out).not.toContain("<img");
    expect(out).not.toContain("<script");
    expect(out).toContain("[a cat]");
  });
  test("opens links apart from the page, and drops script links", () => {
    const out = html("[docs](https://example.com) [bad](javascript:alert(1))");
    expect(out).toContain('target="_blank"');
    expect(out).toContain('rel="noopener noreferrer"');
    expect(out).not.toContain("javascript:");
  });
  test("a code block still open while being written is drawn as code", () => {
    expect(html("```js\nconst a = 1")).toContain("<pre>");
  });
});

describe("two tabs of the page", () => {
  const ids = (list: Conversation[]) => list.map((c) => c.id).sort();
  const known = (k: Partial<Record<keyof Known, string[]>>): Known => ({ stored: new Set(k.stored), changed: new Set(k.changed), removed: new Set(k.removed) });
  const a = chat("a", 1), b = chat("b", 2), c = chat("c", 3);
  test("a tab saves its own conversation beside the one another tab saved meanwhile", () => {
    expect(ids(toSave([b], [a], known({ changed: ["b"] })))).toEqual(["a", "b"]);
    expect(ids(joined([b], [a], known({ changed: ["b"] })))).toEqual(["a", "b"]);
  });
  test("one that another tab removed is not written back, and goes here too", () => {
    const k = known({ stored: ["a", "b"], changed: ["c"] });
    expect(ids(toSave([a, b, c], [b], k))).toEqual(["b", "c"]);
    expect(ids(joined([a, b, c], [b], k))).toEqual(["b", "c"]);
    expect(ids(toSave([a, b], [b], known({ stored: ["a", "b"], changed: ["a"] })))).toEqual(["b"]); // not even while this tab wrote in it
  });
  test("one that this tab removes leaves what another tab saved", () => {
    expect(ids(toSave([b], [a, b, c], known({ stored: ["a", "b"], removed: ["a"] })))).toEqual(["b", "c"]);
  });
  test("one that another tab went on with is taken as it stands there, and this tab's own change is kept", () => {
    const longer = chat("a", 5, "more");
    expect(joined([a], [longer], known({ stored: ["a"] }))[0]).toBe(longer);
    expect(joined([longer], [a], known({ stored: ["a"], changed: ["a"] }))[0]).toBe(longer);
  });
  test("one pushed out of a full list while this tab writes in it was not removed by anybody", () => {
    const full = Array.from({ length: MOST_CHATS }, (_, i) => chat(`n${i}`, 10 + i));
    expect(removedElsewhere("a", full, known({ stored: ["a"], changed: ["a"] }))).toBe(false);
    expect(removedElsewhere("a", full.slice(1), known({ stored: ["a"], changed: ["a"] }))).toBe(true);
  });
  test("a tab is told when another wrote these conversations, and not of anything else", () => {
    const tabs = new EventTarget();
    let told = 0;
    const end = storageChats(fakeStorage(), "k", tabs).watch!(() => void (told += 1));
    const wrote = (key: string | null) => tabs.dispatchEvent(Object.assign(new Event("storage"), { key }));
    wrote("k"), wrote("other"), wrote(null);
    expect(told).toBe(2);
    end();
    wrote("k");
    expect(told).toBe(2);
  });
});

describe("a conversation just deleted", () => {
  test("keeps its place in the list, and is not there twice once it is had back", () => {
    const [a, b, c] = [chat("a", 3), chat("b", 2), chat("c", 1)];
    expect(listed([a, c], [b]).map((x) => [x.chat.id, x.deleted])).toEqual([["a", false], ["b", true], ["c", false]]);
    expect(listed([a, b, c], [b]).map((x) => [x.chat.id, x.deleted])).toEqual([["a", false], ["b", false], ["c", false]]);
  });
  test("comes back with what had been written of a reply, as one that was stopped", () => {
    expect(asStopped(chat("a", 1)).messages.at(-1)).toMatchObject({ content: "ok", stopped: true });
    const asked: Conversation = { ...chat("a", 1), messages: [{ role: "user", content: "hi" }] };
    expect(asStopped(asked)).toBe(asked);
  });
});
