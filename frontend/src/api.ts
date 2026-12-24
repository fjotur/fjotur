// Where the page reads and changes things. One interface, two ways: the host's local interface (docs/web-api.md)
// and made-up data for working on the page without a pool. main.tsx picks one; nothing else knows which.
import { mockBatches } from "./mockBatches";
import { mockSetup } from "./mockSetup";
import type { Batch, BatchPiece, Plan, PlanDraft, Catalog, CatalogReport, Endpoint, NewBatch, NewPool, NoPool, Pool, Setup, PoolGone, PoolRecord, ReplyExtra, Status, Usage, UsageReport, YieldRules, Reading } from "./host";

export class ApiError extends Error {
  constructor(public code: string, message: string, public data: Record<string, unknown> = {}, public status?: number) {
    super(message);
  }
}

// Worth asking again: the host was not reached, or it failed. A 4xx is the host's answer (this machine keeps no record,
// takes no batches...), and asking again only delays the page drawing what it already knows.
export function worthRetrying(error: unknown): boolean {
  return !(error instanceof ApiError) || error.code === "unreachable" || (error.status ?? 500) >= 500;
}

export interface ChatArgs {
  model: string;
  messages: { role: string; content: string }[];
  onToken: (text: string) => void;
  onThinking?: (text: string) => void; // thinking a host sends apart from the answer (reasoning_content)
  onReading?: (reading: Reading) => void; // how far the prompt has been read, before anything is written
  onProgress?: (progress: Progress) => void; // how many tokens are written so far, and how fast, as they come
  temperature?: number; // 0, or left out, takes the best word each time
  thinking?: boolean; // false asks a model that may skip its thinking to skip it; left out, the model's own default
  signal?: AbortSignal;
}

// While a reply is written: its tokens so far and the speed since the first (null until there are two).
export interface Progress {
  tokens: number;
  perSecond: number | null;
}

export interface ChatResult {
  tokens: number;
  perSecond: number | null;
  extra: ReplyExtra;
  stopped?: boolean; // the signal ended it: what came before it is the reply
}

export interface RecordElsewhere {
  elsewhere: string; // the driver, which keeps the record
}

// The entry and its key live on the driver; another machine is told which one that is.
export interface EndpointElsewhere {
  elsewhere: string;
}

export interface Api {
  status(): Promise<Status>;
  pool(): Promise<Pool | NoPool>;
  catalog(): Promise<Catalog>;
  endpoint(): Promise<Endpoint | EndpointElsewhere>;
  pause(): Promise<unknown>;
  resume(): Promise<unknown>;
  setLend(units: Record<string, { memory_gib?: number; threads?: string }>): Promise<unknown>;
  setYield(rules: Partial<YieldRules>): Promise<unknown>; // only what changes
  invite(name: string): Promise<{ invite: string; expires_at: number }>;
  downloadModel(name: string): Promise<unknown>;
  removeModel(name: string): Promise<unknown>;
  // Serve this model in place of what the pool serves now; refused, with nothing changed, while there is work or it does not fit.
  serveModel(name: string): Promise<{ model: string; was: string; restarting: boolean }>;
  setContext(model: string, tokens: number): Promise<{ model: string; tokens: number; restarting: boolean }>;
  newKey(): Promise<Endpoint>;
  leave(purge?: boolean): Promise<unknown>;
  // Show a machine by a name someone gave it; empty goes back to its own name. A member asks the driver itself.
  rename(machine: string, displayName: string): Promise<{ machine: string; display_name: string | null }>;
  chat(args: ChatArgs): Promise<ChatResult>;
  catalogReport(): Promise<CatalogReport>;
  setIdle(minutes: number): Promise<unknown>; // how long an unused model stays loaded; 0 lets go as soon as work ends
  usage(): Promise<Usage | null>; // null: this host collects no usage statistics, so there is nothing to ask
  setUsage(choice: "share" | "no", version: number): Promise<Usage>; // the version is the one the person was shown
  // null: this host keeps no record yet, so the page has no record screen. On a member, where the record is: an answer,
  // not a failure, so asking again does not clear it for a moment (a query with no data forgets its error on refetch).
  record(): Promise<PoolRecord | RecordElsewhere | null>;
  batches(): Promise<Batch[] | null>; // null: this host takes no batches yet
  batch(id: string): Promise<Batch>;
  batchResults(id: string): Promise<BatchPiece[]>;
  submitBatch(batch: NewBatch): Promise<Batch>;
  retryBatch(id: string): Promise<Batch>; // the same way again: new attempts, in this batch
  retryDraft(id: string, instruction: string): Promise<PlanDraft>; // another way: a plan to look at first
  startPlan(plan: string, intent: string): Promise<Batch>;
  plan(id: string): Promise<Plan>;
  cancelBatch(id: string): Promise<Batch>;
  exportUrl(id: string): string;
  // null: a host from before the page could make a pool, which always has one (or is a member) when it runs.
  setup(): Promise<Setup | null>;
  createPool(pool: NewPool): Promise<{ stage: string }>;
}

export function isNoPool(p: Pool | NoPool | null | undefined): p is NoPool {
  return Boolean(p && (p as NoPool).noPool);
}

const POOL_GONE: PoolGone[] = ["driver_unreachable", "not_allowed", "not_driver"];

// The host's local interface on this machine. Every request but the plain reads carries the token the host put in
// the page; the chat goes through the same interface, which adds the front's key, so the page never holds it.
// The host makes a new token each time it starts, and many settings start it again: a page still open reads the new one
// from the page the host serves now, and asks once more.
export function hostApi({ token: first, fetchImpl = fetch }: { token: string; fetchImpl?: typeof fetch }): Api {
  let token = first;
  // Whether there is a newer token than `sent`, which a refused request carried: another one refused beside it may have
  // brought it already. The page is asked for more than once, since a host that has just started may not answer at first.
  const renewed = async (sent: string): Promise<boolean> => {
    for (let tries = 0; token === sent && tries < 3; tries += 1) {
      const page = await fetchImpl("/", { cache: "no-store" }).then((r) => (r.ok ? r.text() : "")).catch(() => "");
      const now = page.match(/<meta\s+name="fjotur-token"\s+content="([^"]+)"/)?.[1];
      if (now === sent) return false;
      if (now && token === sent) token = now;
    }
    return token !== sent;
  };
  const refusedToken = (e: unknown) => e instanceof ApiError && e.code === "bad_token";
  const headers = (signed: boolean) => ({ "Content-Type": "application/json", ...(signed ? { "X-Fjotur-Token": token } : {}) });

  async function call<T>(method: string, path: string, body?: unknown, signed = method !== "GET"): Promise<T> {
    const sent = token;
    try {
      return await callOnce<T>(method, path, body, signed);
    } catch (e) {
      if (!refusedToken(e) || !(await renewed(sent))) throw e;
      return callOnce<T>(method, path, body, signed);
    }
  }

  async function callOnce<T>(method: string, path: string, body: unknown, signed: boolean): Promise<T> {
    let response: Response;
    try {
      response = await fetchImpl(path, { method, headers: headers(signed), body: body === undefined ? undefined : JSON.stringify(body) });
    } catch (e) {
      throw new ApiError("unreachable", (e as Error).message);
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new ApiError(data.code || `http_${response.status}`, data.error || response.statusText, data, response.status);
    return data as T;
  }

  return {
    status: () => call("GET", "/api/status"),
    pool: async () => {
      try {
        return await call<Pool>("GET", "/api/pool");
      } catch (e) {
        if (e instanceof ApiError && (POOL_GONE as string[]).includes(e.code)) return { noPool: e.code as PoolGone, driver: e.data.driver ? String(e.data.driver) : null };
        throw e;
      }
    },
    catalog: () => call("GET", "/api/catalog"),
    // "Not here" is an answer, not a failure: as a failure it would be asked again each time the screen is drawn.
    endpoint: async () => {
      try {
        return await call<Endpoint>("GET", "/api/endpoint", undefined, true);
      } catch (e) {
        if (e instanceof ApiError && e.code === "not_driver") return { elsewhere: String(e.data.driver || "") || "?" };
        throw e;
      }
    },
    pause: () => call("POST", "/api/pause"),
    resume: () => call("POST", "/api/resume"),
    setLend: (units) => call("PUT", "/api/lend", { units }),
    setYield: (rules) => call("PUT", "/api/yield", rules),
    invite: (name) => call("POST", "/api/invite", { name }),
    downloadModel: (name) => call("POST", `/api/models/${encodeURIComponent(name)}/download`),
    removeModel: (name) => call("DELETE", `/api/models/${encodeURIComponent(name)}`),
    serveModel: (name) => call("PUT", "/api/serve", { model: name }),
    setContext: (model, tokens) => call("PUT", "/api/context", { model, tokens }),
    newKey: () => call("POST", "/api/endpoint/key"),
    leave: (purge = false) => call("POST", "/api/leave", { purge }),
    rename: (machine, displayName) => call("PUT", `/api/machines/${encodeURIComponent(machine)}`, { display_name: displayName }),
    chat: async (args) => {
      const ask = () => streamChat({ ...args, url: "/v1/chat/completions", headers: headers(true), fetchImpl });
      const sent = token;
      try {
        return await ask();
      } catch (e) {
        if (!refusedToken(e) || !(await renewed(sent))) throw e;
        return ask();
      }
    },
    catalogReport: () => call("POST", "/api/catalog/report", {}),
    setIdle: (minutes) => call("PUT", "/api/idle", { minutes }),
    usage: async () => {
      try {
        return await call<Usage>("GET", "/api/usage");
      } catch (e) {
        // A host from before usage statistics has no such path; it sends nothing, so the page asks nothing.
        if (e instanceof ApiError && e.code === "not_found") return null;
        throw e;
      }
    },
    setUsage: (choice, version) => call("PUT", "/api/usage", { choice, version }),
    batches: async () => {
      try {
        // Batches hold what people handed in, so even reading them takes the page's token.
        return (await call<{ batches: Batch[] }>("GET", "/api/batches", undefined, true)).batches ?? [];
      } catch (e) {
        if (e instanceof ApiError && e.code === "not_found") return null;
        throw e;
      }
    },
    batch: (id) => call("GET", `/api/batches/${encodeURIComponent(id)}`, undefined, true),
    batchResults: async (id) => (await call<{ pieces: BatchPiece[] }>("GET", `/api/batches/${encodeURIComponent(id)}/results`, undefined, true)).pieces,
    submitBatch: (batch) => call("POST", "/api/batches", batch),
    retryBatch: (id) => call("POST", `/api/batches/${encodeURIComponent(id)}/retry`, {}),
    retryDraft: (id, instruction) => call("POST", `/api/batches/${encodeURIComponent(id)}/retry`, { instruction, draft: true }),
    startPlan: (plan, intent) => call("POST", `/api/plans/${encodeURIComponent(plan)}/start`, { intent }),
    plan: (id) => call("GET", `/api/plans/${encodeURIComponent(id)}`, undefined, true),
    cancelBatch: (id) => call("POST", `/api/batches/${encodeURIComponent(id)}/cancel`),
    // A plain link cannot carry the token header, so the export alone takes it in the address.
    exportUrl: (id) => `/api/batches/${encodeURIComponent(id)}/export?token=${encodeURIComponent(token)}`,
    setup: async () => {
      try {
        return await call<Setup>("GET", "/api/setup");
      } catch (e) {
        if (e instanceof ApiError && e.code === "not_found") return null;
        throw e;
      }
    },
    createPool: (pool) => call("POST", "/api/pool/create", pool),
    record: async () => {
      try {
        return await call<PoolRecord>("GET", "/api/record");
      } catch (e) {
        if (e instanceof ApiError && e.code === "not_found") return null;
        if (e instanceof ApiError && e.code === "not_driver") return { elsewhere: String(e.data.driver || "") || "?" };
        throw e;
      }
    },
  };
}

// An OpenAI-style streaming request. Calls onToken as text comes; resolves with the extra fields the last chunk
// carries (sampling, interrupted, served_by). An interrupted reply with nothing written comes back as a 503 with
// `interrupted` in the body, which is a result here, not an error.
// The speed is how fast the reply was written: from its first token to its last, so a wait for the model to load or
// for the prompt to be read is not counted against it (the load has a line of its own in the reply).
export async function streamChat({ url, headers, model, messages, onToken, onThinking, onReading, onProgress, temperature = 0, thinking, signal, fetchImpl = fetch, clock = () => performance.now() }: ChatArgs & { url: string; headers: Record<string, string>; fetchImpl?: typeof fetch; clock?: () => number }): Promise<ChatResult> {
  let firstAt: number | null = null;
  let response: Response;
  const body: Record<string, unknown> = { model, messages, stream: true, temperature };
  if (thinking !== undefined) body.chat_template_kwargs = { enable_thinking: thinking };
  try {
    response = await fetchImpl(url, { method: "POST", headers, body: JSON.stringify(body), signal });
  } catch (e) {
    if (signal?.aborted) return { tokens: 0, perSecond: null, extra: {}, stopped: true };
    throw new ApiError("unreachable", (e as Error).message);
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    if (data.interrupted) return { tokens: 0, perSecond: null, extra: { interrupted: data.interrupted } };
    // OpenAI's shape keeps the code inside the error; a busy pool also says, in a header, when to come back.
    const after = Number(response.headers.get("Retry-After"));
    throw new ApiError(data.code || data.error?.code || `http_${response.status}`, data.error?.message || data.error || response.statusText,
      after > 0 ? { ...data, retry_after: after } : data, response.status);
  }
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let tokens = 0;
  let pieces = 0;
  let counted: number | null = null; // the host's own count, where it gives one: a piece may hold several tokens
  const extra: ReplyExtra = {};
  const rate = (n: number, at: number) => (firstAt !== null && n > 1 && at > firstAt ? (n - 1) / ((at - firstAt) / 1000) : null);
  let stopped = false;
  for (;;) {
    let part: ReadableStreamReadResult<Uint8Array>;
    try {
      part = await reader.read();
    } catch (e) {
      if (!signal?.aborted) throw e;
      stopped = true;
      break;
    }
    const { value, done } = part;
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      for (const line of block.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;
        const chunk = JSON.parse(payload);
        const delta = chunk.choices?.[0]?.delta;
        // Thinking is written like any other text, so it counts toward how fast the reply was written.
        for (const [text, to] of [[delta?.reasoning_content, onThinking ?? onToken], [delta?.content, onToken]] as const) {
          if (!text) continue;
          if (firstAt === null) firstAt = clock();
          pieces += 1;
          to(text);
        }
        if (typeof chunk.written_tokens === "number") counted = chunk.written_tokens;
        if (typeof chunk.usage?.completion_tokens === "number") counted = chunk.usage.completion_tokens;
        const now = Math.max(pieces, counted ?? 0);
        if (now !== tokens) {
          tokens = now;
          if (onProgress) onProgress({ tokens, perSecond: rate(tokens, clock()) });
        }
        if (chunk.reading && onReading) onReading(chunk.reading);
        if (chunk.sampling) extra.sampling = chunk.sampling;
        if (chunk.interrupted) extra.interrupted = chunk.interrupted;
        // Any other error the stream ends with is the reply failing (a busy pool says so here, with when to come back).
        if (chunk.error && !chunk.interrupted) {
          const about = typeof chunk.error === "string" ? { message: chunk.error } : chunk.error;
          await reader.cancel().catch(() => {});
          throw new ApiError(about.code || "failed", about.message || "the reply failed", about);
        }
        if (chunk.served_by) extra.served_by = chunk.served_by;
        if (typeof chunk.seed === "number") extra.seed = chunk.seed;
        if (chunk.choices?.[0]?.finish_reason === "length") extra.cutShort = true;
      }
    }
  }
  // The first token only marks when writing began; the ones after it are what was written in that time.
  return { tokens, perSecond: firstAt === null ? null : rate(tokens, clock()), extra, ...(stopped ? { stopped } : {}) };
}

// Made-up data from ./mock/, changed in memory, for working on the page without a pool.
// `usageChoice` "no" starts past the usage question, for looking at the other screens (?mock&usage=no); `setup` starts
// on a machine with no pool yet, at one of mockSetup's cases (?mock&setup=no_pool).
// `driverElsewhere` answers as a member whose driver is another machine does (?mock&elsewhere=mini).
export async function mockApi({ base = "./mock", fetchImpl = fetch, clock = () => Date.now() / 1000, usageChoice = "unasked" as "unasked" | "no", setup = null as string | null, chatBusy = false, driverElsewhere = null as string | null } = {}): Promise<Api> {
  const load = async <T,>(name: string): Promise<T> => (await fetchImpl(`${base}/${name}.json`)).json();
  const [status, pool, catalog, record] = await Promise.all([load<Status>("status"), load<Pool & { machines: Record<string, any> }>("pool"), load<Catalog>("catalog"), load<PoolRecord>("record")]);
  const opened = clock();
  const batches = mockBatches(clock);
  const machineSetup = mockSetup(clock, setup);
  let idleMinutes = 15;
  const downloadFrom = new WeakMap<object, number>();
  let busyAnswers = chatBusy ? 1 : 0;
  const fresh = () => {
    const since = clock() - opened;
    for (const placed of Object.values(pool.models || {})) {
      // Bytes loaded per unit, as the host reports them: about 300 MB a layer.
      // The first unit takes the whole 8 s, the others 5 s, so one is ready while another still loads.
      const devices = Object.fromEntries((placed.layers || []).map((r, i) => {
        const total = (r.last - r.first + 1) * 3e8;
        const done = Math.min(total, Math.floor((total * since) / (i === 0 ? 8 : 5)));
        return [r.device, { done, total, ready: done >= total }];
      }));
      placed.warmth = since < 8 ? { state: "warming", since: opened, idle_after_s: idleMinutes * 60, devices, eta_s: 8 - since } : { state: "warm", since: opened + 8, idle_after_s: idleMinutes * 60 };
    }
    // A download moves at 2.5 MB a second from where the file says it stood, so its pace can be shown.
    for (const m of Object.values(pool.machines || {})) for (const roles of Object.values(m.models || {}) as Record<string, any>[]) for (const r of Object.values(roles)) {
      if (r.state !== "downloading") continue;
      if (!downloadFrom.has(r)) downloadFrom.set(r, r.done_bytes);
      r.done_bytes = Math.min(r.total_bytes - 1, Math.round(downloadFrom.get(r)! + since * 2.5e6));
    }
    status.at = clock();
    for (const m of Object.values(pool.machines || {})) if (!m.offline_in_mock) m.reported_at = clock();
  };
  let key = "fj-mock-0000000000007f2a";
  const usage: Usage = { version: 1, choice: usageChoice, chosen_version: usageChoice === "no" ? 1 : null, preview: MOCK_USAGE, sent: [] };
  const endpoint = () => ({ url: "http://127.0.0.1:47312/v1", key });
  return {
    status: async () => (fresh(), structuredClone(status)),
    pool: async () => (fresh(), structuredClone(pool)),
    catalog: async () => structuredClone(catalog),
    endpoint: async () => {
      return driverElsewhere ? { elsewhere: driverElsewhere } : endpoint();
    },
    pause: async () => ((status.paused = true), {}),
    resume: async () => ((status.paused = false), {}),
    setLend: async () => ({}),
    setYield: async (rules) => {
      const memory = status.yield?.memory;
      status.yield = { ...(status.yield as YieldRules), ...rules };
      if (memory) status.yield.memory = { ...memory, ...Object.fromEntries(Object.entries(rules).filter(([k]) => k in memory)) };
      return {};
    },
    invite: async (name) => {
      setTimeout(() => {
        pool.machines[name] = { models: {}, disk_free_bytes: 200e9, paused: false, held: null, units: { [`${name}.gpu`]: { state: "running", memory_bytes: 10 * 2 ** 30 } }, reported_at: clock() };
      }, 4000);
      return { invite: `fj1.${name}.mock-invite`, expires_at: clock() + 3600 };
    },
    downloadModel: async () => ({}),
    removeModel: async () => ({}),
    // The model is served six seconds after it is asked for; one larger than what is lent is refused, as the host does.
    serveModel: async (name) => {
      const was = Object.keys(pool.models || {}).find((n) => !pool.models![n].why_not) ?? "";
      const whole = catalog.models?.[name]?.whole;
      const size = (whole?.in_memory ?? whole?.size ?? 0) / 0.9;
      const lent = 28 * 2 ** 30;
      if (size > lent) throw new ApiError("does_not_fit", "does not fit", { short_gib: (size - lent) / 2 ** 30 }, 409);
      const placed = pool.models![was];
      delete pool.models![was];
      const change = { to: name, from: was, at: clock(), why: null };
      status.serve_change = { ...change, state: "loading" };
      setTimeout(() => {
        pool.models![name] = placed;
        status.serve_change = { ...change, state: "served" };
      }, 6000);
      return { model: name, was, restarting: true };
    },
    // A length that fits is taken at once; one that does not is refused and the one before is kept, as the front does.
    setContext: async (model, tokens) => {
      const placed = pool.models?.[model];
      if (placed?.contexts?.[String(tokens)]?.fits) placed.context = tokens;
      return { model, tokens, restarting: false };
    },
    newKey: async () => ((key = `fj-mock-${Math.random().toString(16).slice(2, 18)}`), endpoint()),
    rename: async (machine, displayName) => {
      const shown = displayName.trim() || null;
      // The real pool lists the driver too, with its version; the made-up one starts without it.
      const report = (pool.machines ||= {})[machine] ||= { version: pool.version };
      if (shown) report.display_name = shown;
      else delete report.display_name;
      return { machine, display_name: shown };
    },
    leave: async () => {
      throw new ApiError("not_built", "leaving from the page is not built yet");
    },
    chat: async ({ onToken, onThinking, onReading, onProgress, thinking, signal }) => {
      // Asked to (?mock&busy), the first question finds the pool busy with a batch, back in 12 s.
      if (busyAnswers > 0) {
        busyAnswers -= 1;
        throw new ApiError("busy", "the pool is busy with a batch", { retry_after: 12 }, 503);
      }
      // Like the real front, the first word waits until the model has loaded.
      while (clock() - opened < 8 && !signal?.aborted) await new Promise((r) => setTimeout(r, 200));
      const placed = Object.values(pool.models || {});
      for (const p of placed) p.working = true;
      // The prompt is read at 1,200 a second here, so a long one shows its progress for a few seconds.
      const total = 4022;
      for (let done = 0; done < total && !signal?.aborted; done = Math.min(total, done + 600)) {
        onReading?.({ done, total });
        await new Promise((r) => setTimeout(r, 500));
      }
      const thought = thinking === false ? [] : Array.from("使用者問天空為什麼是藍的。要講到散射，以及短波長散射得比較多。");
      const words = Array.from("陽光包含各種波長的光，穿過大氣時會被空氣分子**散射**。\n\n- 波長越短，散射越強\n- 所以天空看起來是藍色的\n\n```python\nshort = 450  # nm\nprint(\"blue\" if short < 500 else \"red\")\n```");
      let n = 0;
      for (const [list, to] of [[thought, onThinking ?? onToken], [words, onToken]] as const) {
        for (const w of list) {
          if (signal?.aborted) break;
          await new Promise((r) => setTimeout(r, 40));
          to(w);
          n += 1;
          onProgress?.({ tokens: n, perSecond: n > 1 ? 22 + Math.round(Math.sin(n / 7) * 3) : null });
        }
      }
      for (const p of placed) p.working = false;
      if (signal?.aborted) return { tokens: 0, perSecond: null, extra: {}, stopped: true };
      return { tokens: thought.length + words.length, perSecond: 20, extra: { seed: 12345, served_by: { layers: [{ device: "mini.gpu", first: 1, last: 26 }, { device: "pc.card", first: 27, last: 48 }], helpers: [], by_helper: false, carries: 0 } } };
    },
    setIdle: async (minutes) => ((idleMinutes = minutes), {}),
    usage: async () => structuredClone(usage),
    setUsage: async (choice, version) => {
      Object.assign(usage, { choice, chosen_version: version });
      if (choice === "share" && !usage.sent.length) usage.sent = [{ at: clock() - 3 * 86400, report: MOCK_USAGE[0] }];
      return structuredClone(usage);
    },
    record: async () => structuredClone(record),
    batches: () => batches.list(),
    batch: (id) => batches.get(id),
    batchResults: (id) => batches.results(id),
    submitBatch: (nb) => batches.submit(nb),
    retryBatch: (id) => batches.retry(id),
    retryDraft: (id, instruction) => batches.draft(id, instruction),
    startPlan: (plan) => batches.start(plan),
    plan: (id) => batches.plan(id),
    cancelBatch: (id) => batches.cancel(id),
    exportUrl: () => "#",
    setup: () => machineSetup.read(),
    createPool: (p) => machineSetup.create(p),
    catalogReport: async () => {
      await new Promise((r) => setTimeout(r, 1500));
      return {
        format: 1, fjotur: "1.2.0",
        test: { model: "Qwen/Qwen2.5-14B-Instruct", revision: "3680d0ca4103", temperature: 0, max_tokens: 256, prompt_sha256: "mock" },
        machines: 2,
        devices: [
          { device: 1, kind: "mac", model: "Apple M4 Pro", memory_gb: 64, threads: 14, os: "macOS 26", layers: [1, 26], helper: false },
          { device: 2, kind: "nvidia", model: "NVIDIA GeForce RTX 4070 Ti", memory_gb: 12, os: "Windows 11", layers: [27, 48], helper: false },
        ],
        speed: { read_tokens_per_s: 112.4, write_tokens_per_s: 19.8, input_tokens: 41, output_tokens: 256 },
        answer_sha256: "0f3c…mock",
      };
    },
  };
}

// One week's reports as docs/usage-data.md lays them out: one topic each, coarse values, no names or numbers that stay.
const MOCK_USAGE: UsageReport[] = [
  { topic: "pool", body: { machines: "2+", kinds: ["apple-m-64gb", "nvidia-12gb"] } },
  { topic: "use", body: { machines: "2+", weeks: "2-4", used_this_week: true, tokens: "10k-100k" } },
  { topic: "models", body: { machines: "2+", model: "Qwen3.6-35B-A3B Q4_K_M", write_per_s: "5-10", handoff: false } },
  { topic: "problems", body: { fjotur: "1.4", os: "macos", errors: { install_permission: 1 } } },
];
