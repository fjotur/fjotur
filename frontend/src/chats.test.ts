import { describe, expect, test } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MOST_CHATS, memoryChats, sentBack, storageChats, titleOf, type Conversation } from "./chats";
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
