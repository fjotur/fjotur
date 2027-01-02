// The host client reads each way a member's host can be without the pool, and what a change made off the driver says.
import { describe, expect, test } from "vitest";
import { ApiError, hostApi, streamChat, worthRetrying } from "./api";

function answering(status: number, body: unknown): typeof fetch {
  return (async () => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })) as typeof fetch;
}

describe("a member's pool", () => {
  test("a copy from the driver comes as the pool, with where it came from", async () => {
    const api = hostApi({ token: "t", fetchImpl: answering(200, { machines: {}, via: "mini", age_s: 50, stale: true, driver: "mini" }) });
    expect(await api.pool()).toMatchObject({ via: "mini", stale: true });
  });
  test.each([
    [404, "driver_unreachable", undefined, null],
    [403, "not_allowed", undefined, null],
    [409, "taken_out", "mini", "mini"],
    [409, "not_driver", "mini", "mini"],
  ])("%i %s says why there is no pool", async (status, code, driver, named) => {
    const api = hostApi({ token: "t", fetchImpl: answering(status, { error: "x", code, driver }) });
    expect(await api.pool()).toEqual({ noPool: code, driver: named });
  });
  test.each([["api_not_here", "off", "off"], ["api_not_here", "new", "new"], ["not_driver", undefined, "not_driver"]])("a member without the API at its own address is an answer, not a failure: %s %s", async (code, why, given) => {
    const api = hostApi({ token: "t", fetchImpl: answering(409, { error: "said by the host", code, why }) });
    expect(await api.endpoint()).toEqual({ why: given, said: "said by the host" });
  });
  test("a pool-wide change made on a member names the driver", async () => {
    const api = hostApi({ token: "t", fetchImpl: answering(409, { error: "x", code: "not_driver", driver: "mini" }) });
    const err = await api.invite("macbook").catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect([err.code, err.data.driver]).toEqual(["not_driver", "mini"]);
  });
});

describe("chat", () => {
  test("asks with the temperature given and keeps the seed the reply was written with", async () => {
    let sent: Record<string, unknown> = {};
    const stream = 'data: {"choices":[{"delta":{"content":"Hi"}}],"seed":42}\n\ndata: [DONE]\n\n';
    const fetchImpl = (async (_url: string, init: RequestInit) => {
      sent = JSON.parse(String(init.body));
      return new Response(stream, { status: 200 });
    }) as unknown as typeof fetch;
    const api = hostApi({ token: "t", fetchImpl });
    const got = await api.chat({ model: "m", messages: [], onToken: () => {}, temperature: 0.7 });
    expect(sent.temperature).toBe(0.7);
    expect(got.extra.seed).toBe(42);
  });
  test("the speed counts only the writing, not the wait for the model to load before the first token", async () => {
    const piece = (t: string) => `data: {"choices":[{"delta":{"content":"${t}"}}]}\n\n`;
    const stream = piece("a") + piece("b") + piece("c") + piece("d") + piece("e") + "data: [DONE]\n\n";
    const fetchImpl = (async () => new Response(stream, { status: 200 })) as unknown as typeof fetch;
    // 5 s pass before the first token (loading); the reading clock then says 0.5 s for the last four.
    const times = [5000, 5500];
    const got = await streamChat({ url: "/v1/chat/completions", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, clock: () => times.shift()! });
    expect(got.tokens).toBe(5);
    expect(got.perSecond).toBe(8);
  });
  test("tokens that came together with the first piece were not written in the time after it", async () => {
    const piece = (t: string, n: number) => `data: {"choices":[{"delta":{"content":"${t}"}}],"written_tokens":${n}}\n\n`;
    const read = (ms: number) => {
      const times = [5000, 5000 + ms];
      const fetchImpl = (async () => new Response(piece("many ", 30) + piece("more", 40), { status: 200 })) as unknown as typeof fetch;
      return streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, clock: () => times.shift()! });
    };
    expect(await read(500)).toMatchObject({ tokens: 40, perSecond: 20 });
    expect(await read(2)).toMatchObject({ tokens: 40, perSecond: null }); // the whole reply came at once
  });
  test("a reply that comes in one piece has no speed to tell, however long its end is waited for", async () => {
    const times = [5000, 9000];
    const fetchImpl = (async () => new Response('data: {"choices":[{"delta":{"content":"all of it"}}],"written_tokens":40}\n\n', { status: 200 })) as unknown as typeof fetch;
    const got = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, clock: () => times.shift()! });
    expect(got).toMatchObject({ tokens: 40, perSecond: null });
  });
  test("a reply of one token has no speed to tell", async () => {
    const fetchImpl = (async () => new Response('data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: [DONE]\n\n', { status: 200 })) as unknown as typeof fetch;
    const got = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, clock: () => 1 });
    expect(got.perSecond).toBeNull();
  });
});

describe("batches", () => {
  test("reading batches carries the page's token, since they hold what people handed in", async () => {
    const seen: Record<string, string | undefined> = {};
    const fetchImpl = (async (url: string, init: RequestInit) => {
      seen[url] = (init.headers as Record<string, string>)["X-Fjotur-Token"];
      return new Response(url.endsWith("/results") ? '{"pieces": []}' : url.endsWith("batches") ? '{"batches": [{"id": "b1"}]}' : "{}", { status: 200 });
    }) as unknown as typeof fetch;
    const api = hostApi({ token: "t", fetchImpl });
    expect((await api.batches())?.map((b) => b.id)).toEqual(["b1"]); // the host wraps the list
    await api.batch("b1");
    await api.batchResults("b1");
    expect(Object.values(seen)).toEqual(["t", "t", "t"]);
  });
});

describe("exporting a batch", () => {
  const host = (token: string) => {
    const asked: { url: string; token: string | undefined }[] = [];
    const fetchImpl = (async (url: string, init: RequestInit = {}) => {
      const given = (init.headers as Record<string, string> | undefined)?.["X-Fjotur-Token"];
      asked.push({ url, token: given });
      return given === token ? new Response("zip", { headers: { "Content-Disposition": 'attachment; filename="notes.zip"' } }) : new Response('{"code": "bad_token"}', { status: 403 });
    }) as unknown as typeof fetch;
    return { asked, api: hostApi({ token: "t", kept: () => token, fetchImpl }) };
  };
  test("is a file fetched with the token in a header, which no address holds", async () => {
    const { asked, api } = host("t");
    const file = await api.exportBatch("b1");
    expect([file.name, await file.data.text()]).toEqual(["notes.zip", "zip"]);
    expect(asked).toEqual([{ url: "/api/batches/b1/export", token: "t" }]);
  });
  test("one cut off half way is an error, not a file", async () => {
    const body = new ReadableStream<Uint8Array>({ start: (c) => c.enqueue(new Uint8Array(3)), pull: (c) => c.error(new Error("reset")) });
    const fetchImpl = (async () => new Response(body, { status: 200 })) as unknown as typeof fetch;
    await expect(hostApi({ token: "t", fetchImpl }).exportBatch("b1")).rejects.toMatchObject({ code: "not_whole" });
  });
  test("goes on with the token the browser keeps now", async () => {
    const { asked, api } = host("new");
    expect((await api.exportBatch("b1")).name).toBe("notes.zip");
    expect(asked.map((a) => a.token)).toEqual(["t", "new"]);
  });
});

describe("redoing another way", () => {
  test("a new instruction asks for a draft plan; the same way again asks for nothing more; a plan starts with its intent", async () => {
    const sent: [string, unknown][] = [];
    const fetchImpl = (async (url: string, init: RequestInit) => {
      sent.push([url, JSON.parse(String(init.body))]);
      return new Response("{}", { status: 200 });
    }) as unknown as typeof fetch;
    const api = hostApi({ token: "t", fetchImpl });
    await api.retryBatch("b1");
    await api.retryDraft("b1", "new way");
    await api.startPlan("plan_1", "i1");
    expect(sent).toEqual([
      ["/api/batches/b1/retry", {}],
      ["/api/batches/b1/retry", { instruction: "new way", draft: true }],
      ["/api/plans/plan_1/start", { intent: "i1" }],
    ]);
  });
});

describe("thinking", () => {
  test("thinking sent apart goes to onThinking and counts as written; the prompt's progress comes before", async () => {
    const stream = 'data: {"choices":[],"reading":{"done":2000,"total":4022}}\n\n'
      + 'data: {"choices":[{"delta":{"reasoning_content":"hm"}}]}\n\n'
      + 'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n';
    const fetchImpl = (async () => new Response(stream, { status: 200 })) as unknown as typeof fetch;
    const seen: string[] = [];
    const got = await streamChat({
      url: "/x", headers: {}, model: "m", messages: [], fetchImpl, clock: () => 1,
      onToken: (t) => seen.push(`answer:${t}`), onThinking: (t) => seen.push(`think:${t}`), onBefore: (b) => seen.push(b?.kind === "reading" ? `read:${b.reading?.done}/${b.reading?.total}` : String(b)),
    });
    expect(seen).toEqual(["read:2000/4022", "think:hm", "answer:Hi"]);
    expect(got.tokens).toBe(2);
  });
  test("before anything is written, what the pool said last of the request is told as it comes", async () => {
    const said = [{ stage: "queued", ahead: 2 }, { stage: "queued" }, { stage: "queued", ahead: 0 }, { stage: "reading", reading: { done: 0, total: 5230 } }, { reading: { done: 512, total: 5230 } },
      { stage: "queued", ahead: 1 }, { stage: "reading" }, { stage: "weighing" }, {}];
    const stream = said.map((s) => `data: ${JSON.stringify({ choices: [], ...s })}\n\n`).join("") + ': keep-alive\n\ndata: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n';
    const seen: unknown[] = [];
    await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: (t) => seen.push(t), onBefore: (b) => seen.push(b), fetchImpl: (async () => new Response(stream, { status: 200 })) as unknown as typeof fetch });
    expect(seen).toEqual([
      { kind: "queued", ahead: 2 }, { kind: "queued", ahead: null }, { kind: "queued", ahead: 0 },
      { kind: "reading", reading: { done: 0, total: 5230 } }, { kind: "reading", reading: { done: 512, total: 5230 } },
      { kind: "queued", ahead: 1 }, { kind: "reading", reading: null }, null, "Hi", // a stage it does not know is not known
    ]);
  });
  test("turning thinking off asks for it; left alone, nothing is asked", async () => {
    const bodies: Record<string, unknown>[] = [];
    const fetchImpl = (async (_url: string, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return new Response("data: [DONE]\n\n", { status: 200 });
    }) as unknown as typeof fetch;
    await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, thinking: false });
    await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl });
    expect(bodies[0].chat_template_kwargs).toEqual({ enable_thinking: false });
    expect("chat_template_kwargs" in bodies[1]).toBe(false);
  });
});

describe("usage statistics", () => {
  test("a host without usage statistics has nothing to ask", async () => {
    const api = hostApi({ token: "t", fetchImpl: answering(404, { error: "nothing at /api/usage", code: "not_found" }) });
    expect(await api.usage()).toBeNull();
  });
  test("the choice is sent with the version the person was shown", async () => {
    let sent: { method?: string; body?: unknown } = {};
    const fetchImpl = (async (_url: string, init: RequestInit) => {
      sent = { method: init.method, body: JSON.parse(String(init.body)) };
      return new Response(JSON.stringify({ version: 1, choice: "no", chosen_version: 1, preview: [], sent: [] }), { status: 200 });
    }) as unknown as typeof fetch;
    await hostApi({ token: "t", fetchImpl }).setUsage("no", 1);
    expect(sent).toEqual({ method: "PUT", body: { choice: "no", version: 1 } });
  });
});

describe("the record", () => {
  test("a host that keeps no record has none", async () => {
    const api = hostApi({ token: "t", fetchImpl: answering(404, { error: "nothing at /api/record", code: "not_found" }) });
    expect(await api.record()).toBeNull();
  });
  test("a host that has no card, by whatever refusal, has none; another failure is one", async () => {
    for (const status of [403, 404]) expect(await hostApi({ token: "t", fetchImpl: answering(status, { error: "no", code: status === 404 ? "not_found" : "refused" }) }).recordCard()).toBeNull();
    await expect(hostApi({ token: "t", fetchImpl: answering(500, { error: "broken", code: "failed" }) }).recordCard()).rejects.toThrow();
  });
  test("a file goes to the host just as it was chosen, with the token", async () => {
    const sent: RequestInit[] = [];
    const api = hostApi({ token: "t", fetchImpl: (async (_: string, init: RequestInit) => (sent.push(init), new Response("{}"))) as typeof fetch });
    await api.lookAtBackup('{"a": 1.0 }');
    expect(await (sent[0].body as Blob).text()).toBe('{"a": 1.0 }');
    expect((sent[0].headers as Record<string, string>)["X-Fjotur-Token"]).toBe("t");
  });
  test("a member says where the record is", async () => {
    const api = hostApi({ token: "t", fetchImpl: answering(409, { error: "ask the driver", code: "not_driver", driver: "mini" }) });
    expect(await api.record()).toEqual({ elsewhere: "mini" });
  });
});

describe("stopping", () => {
  test("stopped before the answer began: no error, nothing written", async () => {
    const stop = new AbortController();
    const fetchImpl = (async () => {
      stop.abort();
      throw new DOMException("aborted", "AbortError");
    }) as unknown as typeof fetch;
    const got = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, signal: stop.signal });
    expect(got.stopped).toBe(true);
    expect(got.tokens).toBe(0);
  });
  test("stopped while writing: what came before is kept", async () => {
    const stop = new AbortController();
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'));
      },
      pull() {
        return new Promise((_, reject) => stop.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))));
      },
    });
    const fetchImpl = (async () => new Response(body, { status: 200 })) as unknown as typeof fetch;
    const seen: string[] = [];
    const going = streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: (t) => (seen.push(t), stop.abort()), fetchImpl, signal: stop.signal, clock: () => 1 });
    const got = await going;
    expect(seen).toEqual(["Hel"]);
    expect(got.stopped).toBe(true);
  });
  test("a broken stream that was not stopped is still an error", async () => {
    const body = new ReadableStream<Uint8Array>({ pull(c) { c.error(new Error("reset")); } });
    const fetchImpl = (async () => new Response(body, { status: 200 })) as unknown as typeof fetch;
    await expect(streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl })).rejects.toMatchObject({ code: "line_lost", message: "reset" });
  });
});

describe("running out", () => {
  test("a reply that ended for want of positions says so", async () => {
    const stream = 'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n';
    const fetchImpl = (async () => new Response(stream, { status: 200 })) as unknown as typeof fetch;
    const got = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, clock: () => 1 });
    expect(got.extra.cutShort).toBe(true);
  });
});

describe("asking again", () => {
  test("a host's 4xx answer is taken as it is; not reaching it, or its failing, is asked again", async () => {
    const api = hostApi({ token: "t", fetchImpl: answering(403, { code: "not_allowed", error: "batches are taken on the driver" }) });
    const refused = await api.batches().catch((e) => e);
    expect(refused).toBeInstanceOf(ApiError);
    expect(refused.status).toBe(403);
    expect(worthRetrying(refused)).toBe(false);
    expect(worthRetrying(new ApiError("unreachable", "connection refused"))).toBe(true);
    expect(worthRetrying(new ApiError("failed", "boom", {}, 500))).toBe(true);
  });
});

describe("a busy pool", () => {
  test("is said by its code and when to come back, in the page's words", async () => {
    const { failureOf } = await import("./chatState");
    const fetchImpl = async () => new Response(JSON.stringify({ error: { message: "every seat is taken", type: "server_error", code: "busy" } }), { status: 503, headers: { "Retry-After": "130" } });
    const err = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe("busy");
    expect(failureOf(err)).toEqual({ key: "chatBusy", vars: { count: 3 } });
    expect(failureOf(new ApiError("busy", "x", {}))).toEqual({ key: "chatBusyLater" });
  });
});

describe("a busy pool by way of the meeting point", () => {
  test("answered whole: the code and when to come back are at the top", async () => {
    const { failureOf } = await import("./chatState");
    const fetchImpl = async () => new Response(JSON.stringify({ error: "every seat is taken", code: "busy", retry_after: 240 }), { status: 503, headers: { "Retry-After": "240" } });
    const err = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl }).catch((e) => e);
    expect(failureOf(err)).toEqual({ key: "chatBusy", vars: { count: 4 } });
  });
  test("streamed: the last event is the error, with no header to read", async () => {
    const { failureOf } = await import("./chatState");
    const events = 'data: {"error": {"message": "every seat is taken", "type": "server_error", "code": "busy", "retry_after": 240}}\n\n';
    const fetchImpl = async () => new Response(events, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    const err = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(failureOf(err)).toEqual({ key: "chatBusy", vars: { count: 4 } });
  });
});

describe("the speed of a reply relayed in pieces", () => {
  test("counts the tokens the host says it wrote, not the pieces they came in", async () => {
    const piece = (t: string) => `data: {"choices":[{"delta":{"content":"${t}"}}]}\n\n`;
    const end = 'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":9}}\n\n';
    const fetchImpl = (async () => new Response(piece("abc") + piece("def") + end + "data: [DONE]\n\n", { status: 200 })) as unknown as typeof fetch;
    const times = [0, 1000];
    const got = await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, fetchImpl, clock: () => times.shift()! });
    expect(got.tokens).toBe(9);
    expect(got.perSecond).toBe(8);
  });
  test("tells how far it has got as the pieces come, by the host's running count where it gives one", async () => {
    const piece = (t: string, n: number) => `data: {"choices":[{"delta":{"content":"${t}"}}],"written_tokens":${n}}\n\n`;
    const fetchImpl = (async () => new Response(piece("ab", 2) + piece("cdef", 6) + "data: [DONE]\n\n", { status: 200 })) as unknown as typeof fetch;
    const seen: number[] = [];
    await streamChat({ url: "/x", headers: {}, model: "m", messages: [], onToken: () => {}, onProgress: (p) => seen.push(p.tokens), fetchImpl, clock: () => 0 });
    expect(seen).toEqual([2, 6]);
  });
});

describe("a page whose token was changed", () => {
  const host = (keptNow: string) => {
    const asked: { path: string; token: string | null }[] = [];
    const fetchImpl = (async (path: string, init: RequestInit = {}) => {
      const token = new Headers(init.headers).get("X-Fjotur-Token");
      asked.push({ path, token });
      if (token !== "new") return new Response(JSON.stringify({ code: "bad_token", error: "this request does not carry the page's token" }), { status: 403 });
      return path.startsWith("/v1") ? new Response('data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n') : new Response("{}");
    }) as typeof fetch;
    return { asked, api: hostApi({ token: "old", kept: () => keptNow, fetchImpl }) };
  };
  test("takes the one the browser keeps now, asks once more, and goes on with it", async () => {
    const { asked, api } = host("new");
    await api.pause();
    await api.resume();
    expect(asked.map((a) => [a.path, a.token])).toEqual([["/api/pause", "old"], ["/api/pause", "new"], ["/api/resume", "new"]]);
  });
  test("a question is asked again too", async () => {
    const { api } = host("new");
    const got: string[] = [];
    await api.chat({ model: "m", messages: [], onToken: (t) => got.push(t) });
    expect(got).toEqual(["hi"]);
  });
  test("several refused at once are all asked again", async () => {
    const { api } = host("new");
    await expect(Promise.all([api.pause(), api.setIdle(5), api.resume()])).resolves.toHaveLength(3);
  });
  test("where the browser keeps no newer one, the refusal stands", async () => {
    for (const same of ["old", ""]) {
      const { asked, api } = host(same);
      await expect(api.pause()).rejects.toMatchObject({ code: "bad_token" });
      expect(asked.length).toBe(1);
    }
  });
  test("a plain read carries the token as well", async () => {
    const { asked, api } = host("new");
    await api.status();
    expect(asked.at(-1)).toEqual({ path: "/api/status", token: "new" });
  });
});

test("why a question had no answer is said in the page's words where it has them", async () => {
  const { failureOf } = await import("./chatState");
  const long = "the prompt is 21160 tokens; 'Qwen/Qwen2.5-0.5B-Instruct' is served here for at most 8192, the prompt and the answer together";
  expect(failureOf(new ApiError("http_400", long, {}, 400))).toEqual({ key: "chatTooLong", vars: { tokens: (21160).toLocaleString(), most: (8192).toLocaleString() } });
  expect(failureOf(new ApiError("not_served", "this model is not served right now", {}, 503)).key).toBe("chatNotServed");
  expect(failureOf(new ApiError("http_404", "no model called 'm' is served here", {}, 404)).key).toBe("chatNotServed");
  expect(failureOf(new ApiError("failed", "the entry did not answer: refused", {}, 502)).key).toBe("chatNotReady");
  expect(failureOf(new ApiError("unknown_model", "the pool does not serve 'm'", {}, 404)).key).toBe("chatNotServed");
  expect(failureOf(new ApiError("line_lost", "network error")).key).toBe("chatLost");
  expect(failureOf(new ApiError("failed", "request 7 failed", { type: "server_error" })).key).toBe("chatFaulted");
  expect(failureOf(new ApiError("unreachable", "Failed to fetch")).key).toBe("offlineHost");
  expect(failureOf(new ApiError("driver_unreachable", "x", {}, 503)).key).toBe("chatNoPool");
  expect(failureOf(new ApiError("http_400", "something else", {}, 400))).toEqual({ key: "errorGeneric", vars: { msg: "something else" } });
});
