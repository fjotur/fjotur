// Where the page reads and changes things. One interface, two ways: the host's local interface (docs/web-api.md)
// and made-up data for working on the page without a pool. main.tsx picks one; nothing else knows which.
import { mockBatches } from "./mockBatches";
import { withCard } from "./mockCard";
import { mockSetup } from "./mockSetup";
import type { ModelFiles, Batch, BatchPiece, Plan, PlanDraft, Catalog, CatalogReport, Endpoint, NewBatch, NewPool, NoPool, Pool, Setup, PoolGone, PoolCard, PoolRecord, RecordLook, ReplyExtra, Status, Usage, UsageReport, YieldRules, Before, Reading } from "./host";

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
  onBefore?: (before: Before | null) => void; // what it waits for, before anything is written; null: not known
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

// Why another machine than the driver does not answer the API at its own address just now: the host's code
// (src/fjotur/host/entry_here.py), and its own words for one this page has no sentence for.
export interface EndpointNotHere {
  why: string;
  said: string;
}

export interface Api {
  status(): Promise<Status>;
  pool(): Promise<Pool | NoPool>;
  catalog(): Promise<Catalog>;
  endpoint(): Promise<Endpoint | EndpointNotHere>;
  letAsk(machine: string, on: boolean): Promise<{ machine: string; on: boolean }>; // whether that machine's own programs may ask the API; on the driver only
  pause(): Promise<unknown>;
  resume(): Promise<unknown>;
  setLend(units: Record<string, { memory_gib?: number; threads?: string }>): Promise<unknown>;
  setYield(rules: Partial<YieldRules>): Promise<unknown>; // only what changes
  invite(name: string): Promise<{ invite: string; expires_at: number }>;
  downloadModel(name: string): Promise<unknown>;
  removeModel(name: string): Promise<unknown>;
  // The files of a model that is not run, on every machine of the pool that answers; each says later how it went (`model_files`).
  deleteModelFiles(name: string): Promise<unknown>;
  seenFilesGone(): Promise<unknown>; // this machine's owner has read which model files were deleted here from another
  // Serve this model in place of what the pool serves now; refused, with nothing changed, while there is work or it does not fit.
  // `anyway`: also one that its host may stop for the owner's memory; without it, such a one is refused with `can_anyway`.
  loadAhead(model: string): Promise<{ model: string; state: string | null }>;
  serveModel(name: string, anyway?: boolean): Promise<{ model: string; was: string; restarting: boolean }>;
  setContext(model: string, tokens: number): Promise<{ model: string; tokens: number; restarting: boolean }>;
  setSeats(model: string, seats: number | null): Promise<unknown>; // how many requests at once, as setContext; null: as many as the pool finds best, for which it starts again
  newKey(): Promise<Endpoint>;
  // Show a machine by a name someone gave it; empty goes back to its own name. A member asks the driver itself.
  removeMachine(machine: string): Promise<{ machine: string; removed: boolean }>; // on the driver: its credential lets it in no more
  rename(machine: string, displayName: string): Promise<{ machine: string; display_name: string | null }>;
  chat(args: ChatArgs): Promise<ChatResult>;
  catalogReport(): Promise<CatalogReport>;
  setIdle(minutes: number): Promise<unknown>; // how long an unused model stays loaded; 0 lets go as soon as work ends
  usage(): Promise<Usage | null>; // null: this host collects no usage statistics, so there is nothing to ask
  setUsage(choice: "share" | "no", version: number): Promise<Usage>; // the version is the one the person was shown
  // null: this host keeps no record yet, so the page has no record screen. On a member, where the record is: an answer,
  // not a failure, so asking again does not clear it for a moment (a query with no data forgets its error on refetch).
  record(): Promise<PoolRecord | RecordElsewhere | null>;
  recordCard(): Promise<PoolCard | null>; // null: an older host, which has no such path or lets nobody have it
  recordBackup(): Promise<string>; // the whole record, to be saved as it is
  lookAtBackup(file: string): Promise<RecordLook>; // changes nothing
  putBackup(file: string): Promise<{ card: PoolCard }>;
  namePool(name: string): Promise<{ card: PoolCard }>; // empty takes the name away
  batches(): Promise<Batch[] | null>; // null: this host takes no batches yet
  batch(id: string): Promise<Batch>;
  batchResults(id: string): Promise<BatchPiece[]>;
  submitBatch(batch: NewBatch): Promise<Batch>;
  retryBatch(id: string): Promise<Batch>; // the same way again: new attempts, in this batch
  retryDraft(id: string, instruction: string): Promise<PlanDraft>; // another way: a plan to look at first
  startPlan(plan: string, intent: string): Promise<Batch>;
  plan(id: string): Promise<Plan>;
  cancelBatch(id: string): Promise<Batch>;
  exportBatch(id: string): Promise<{ name: string; data: Blob }>; // the results as one file
  // null: a host from before the page could make a pool, which always has one (or is a member) when it runs.
  setup(): Promise<Setup | null>;
  createPool(pool: NewPool): Promise<{ stage: string }>;
}

export function isNoPool(p: Pool | NoPool | null | undefined): p is NoPool {
  return Boolean(p && (p as NoPool).noPool);
}

const POOL_GONE: PoolGone[] = ["driver_unreachable", "not_allowed", "taken_out", "not_driver"];

// The host's local interface on this machine. Every request carries the token the owner's browser was opened with
// (``wayIn.ts``); the chat goes through the same interface, which adds the front's key, so the page never holds it.
// Where a request is refused, the page may have been opened anew in another tab, with a newer token: ``kept`` reads the
// one the browser keeps now, and the request is asked once more. ``language``: the page's, for the words a refusal comes with.
export function hostApi({ token: first, kept = () => "", language = () => "en", fetchImpl = fetch }: { token: string; kept?: () => string; language?: () => string; fetchImpl?: typeof fetch }): Api {
  let token = first;
  const renewed = (sent: string): boolean => {
    if (token === sent) token = kept() || token;
    return token !== sent;
  };
  const refusedToken = (e: unknown) => e instanceof ApiError && e.code === "bad_token";
  const headers = () => ({ "Content-Type": "application/json", "X-Fjotur-Token": token, "Accept-Language": language() });

  // Asks once more where the host refused the token of before and there is a newer one.
  async function again<T>(ask: () => Promise<T>): Promise<T> {
    const was = token;
    try {
      return await ask();
    } catch (e) {
      if (!refusedToken(e) || !renewed(was)) throw e;
      return ask();
    }
  }
  const sent = (path: string, init: RequestInit) => fetchImpl(path, init).catch((e) => {
    throw new ApiError("unreachable", (e as Error).message);
  });
  const refusal = (response: Response, data: { code?: string; error?: string }) =>
    new ApiError(data.code || `http_${response.status}`, data.error || response.statusText, data, response.status);

  // A Blob goes as it is: a file someone chose, read by nobody on the way.
  const call = <T,>(method: string, path: string, body?: unknown): Promise<T> => again(async () => {
    const response = await sent(path, { method, headers: headers(), body: body === undefined || body instanceof Blob ? body : JSON.stringify(body) });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw refusal(response, data);
    return data as T;
  });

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
        return await call<Endpoint>("GET", "/api/endpoint");
      } catch (e) {
        if (e instanceof ApiError && (e.code === "api_not_here" || e.code === "not_driver")) return { why: String(e.data.why || e.code), said: e.message };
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
    seenFilesGone: () => call("POST", "/api/files-gone/seen"),
    deleteModelFiles: (name) => call("DELETE", `/api/models/${encodeURIComponent(name)}/files`),
    loadAhead: (model) => call("POST", "/v1/models/load", { model }),
    serveModel: (name, anyway) => call("PUT", "/api/serve", { model: name, ...(anyway ? { anyway } : {}) }),
    setContext: (model, tokens) => call("PUT", "/api/context", { model, tokens }),
    setSeats: (model, seats) => call("PUT", "/api/seats", { model, seats }),
    newKey: () => call("POST", "/api/endpoint/key"),
    removeMachine: (machine) => call("DELETE", `/api/machines/${encodeURIComponent(machine)}`),
    letAsk: (machine, on) => call("PUT", `/api/machines/${encodeURIComponent(machine)}/api`, { on }),
    rename: (machine, displayName) => call("PUT", `/api/machines/${encodeURIComponent(machine)}`, { display_name: displayName }),
    chat: (args) => again(() => streamChat({ ...args, url: "/v1/chat/completions", headers: headers(), fetchImpl })),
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
        return (await call<{ batches: Batch[] }>("GET", "/api/batches")).batches ?? [];
      } catch (e) {
        if (e instanceof ApiError && e.code === "not_found") return null;
        throw e;
      }
    },
    batch: (id) => call("GET", `/api/batches/${encodeURIComponent(id)}`),
    batchResults: async (id) => (await call<{ pieces: BatchPiece[] }>("GET", `/api/batches/${encodeURIComponent(id)}/results`)).pieces,
    submitBatch: (batch) => call("POST", "/api/batches", batch),
    retryBatch: (id) => call("POST", `/api/batches/${encodeURIComponent(id)}/retry`, {}),
    retryDraft: (id, instruction) => call("POST", `/api/batches/${encodeURIComponent(id)}/retry`, { instruction, draft: true }),
    startPlan: (plan, intent) => call("POST", `/api/plans/${encodeURIComponent(plan)}/start`, { intent }),
    plan: (id) => call("GET", `/api/plans/${encodeURIComponent(id)}`),
    cancelBatch: (id) => call("POST", `/api/batches/${encodeURIComponent(id)}/cancel`),
    // Fetched like the rest, not a link to follow: the token would stay in the browser's list of downloads.
    exportBatch: (id) => again(async () => {
      const response = await sent(`/api/batches/${encodeURIComponent(id)}/export`, { headers: headers() });
      if (!response.ok) throw refusal(response, await response.json().catch(() => ({})));
      const name = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1];
      const data = await response.blob().catch((e) => {
        throw new ApiError("not_whole", (e as Error).message); // cut off, or more than the browser would hold
      });
      return { name: name ?? `${id}.zip`, data };
    }),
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
    recordCard: async () => {
      try {
        return (await call<{ card: PoolCard }>("GET", "/api/record/card")).card;
      } catch (e) {
        if (e instanceof ApiError && (e.status === 403 || e.status === 404)) return null;
        throw e;
      }
    },
    recordBackup: async () => JSON.stringify(await call<unknown>("GET", "/api/record/backup")),
    lookAtBackup: (file) => call("POST", "/api/record/backup/look", new Blob([file])),
    putBackup: (file) => call("PUT", "/api/record/backup", new Blob([file])),
    namePool: (name) => call("PUT", "/api/record/name", { name }),
  };
}

// What a chunk says of a request nothing is written of yet (docs/web-api.md, "Thinking and prompt reading in chat"):
// undefined where it says nothing of it, null for a stage this page does not know.
function beforeOf(chunk: { stage?: unknown; ahead?: unknown; reading?: Reading }): Before | null | undefined {
  if (chunk.stage === "queued") return { kind: "queued", ahead: typeof chunk.ahead === "number" ? chunk.ahead : null };
  if (chunk.stage === "reading" || (chunk.stage === undefined && chunk.reading)) return { kind: "reading", reading: chunk.reading ?? null };
  return chunk.stage === undefined ? undefined : null;
}

// An OpenAI-style streaming request. Calls onToken as text comes; resolves with the extra fields the last chunk
// carries (sampling, interrupted, served_by). An interrupted reply with nothing written comes back as a 503 with
// `interrupted` in the body, which is a result here, not an error.
// The speed is how fast the reply was written: from its first token to its last, so a wait for the model to load or
// for the prompt to be read is not counted against it (the load has a line of its own in the reply). A reply that comes
// all at once, as a short one passed on by another machine does, says nothing of how fast it was written: no speed then.
const SPEED_OVER_MS = 200;
export async function streamChat({ url, headers, model, messages, onToken, onThinking, onBefore, onProgress, temperature = 0, thinking, signal, fetchImpl = fetch, clock = () => performance.now() }: ChatArgs & { url: string; headers: Record<string, string>; fetchImpl?: typeof fetch; clock?: () => number }): Promise<ChatResult> {
  let firstAt: number | null = null;
  let withFirst = 0; // how many tokens the first piece held: written before it came, so not in the time after it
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
  const rate = (n: number, at: number) => (firstAt !== null && n > withFirst && at - firstAt >= SPEED_OVER_MS ? (n - withFirst) / ((at - firstAt) / 1000) : null);
  let stopped = false;
  for (;;) {
    let part: ReadableStreamReadResult<Uint8Array>;
    try {
      part = await reader.read();
    } catch (e) {
      if (!signal?.aborted) throw new ApiError("line_lost", (e as Error).message);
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
        if (firstAt !== null && withFirst === 0) withFirst = now;
        if (now !== tokens) {
          tokens = now;
          if (onProgress) onProgress({ tokens, perSecond: rate(tokens, clock()) });
        }
        const before = beforeOf(chunk);
        if (before !== undefined && onBefore) onBefore(before);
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
  // The first piece only marks when writing began; the tokens after it are what was written in that time.
  return { tokens, perSecond: firstAt === null ? null : rate(tokens, clock()), extra, ...(stopped ? { stopped } : {}) };
}

// Made-up data from ./mock/, changed in memory, for working on the page without a pool.
// `usageChoice` "no" starts past the usage question, for looking at the other screens (?mock&usage=no); `setup` starts
// on a machine with no pool yet, at one of mockSetup's cases (?mock&setup=no_pool).
// `stopped` has these machines' models stopped for memory (?mock&stopped=mini,pc), 1.3 GiB short and tried again in 14 minutes.
// `waits` has them not started yet instead (?mock&stopped=mini&waits=short): short or slow, by what keeping less leads to; closing, where only that helps; or room, once there is enough.
// `card` picks the pool whose card is shown, one of mockCard's (?mock&card=first); "no" is a host that keeps none.
// `length` has the running model at a shorter length than was set (room: what is missing waits for room; hours: for its hours; kept: for the conversations to be kept),
// to fewer at once (fewer, or both), or remembering nothing (none, seats, lend: what would have it remember some) (?mock&length=hours#/models).
// `retired` makes the model the pool runs one no longer offered, with this one in its place (?mock&retired=<model>).
// `chatQueued` has a question wait behind two others, and its prompt read slowly (?mock&queued).
// `takenOut` is a machine the driver took out of the pool (?mock&taken&elsewhere=mini).
// `gone` names a machine last heard of two days ago (?mock&gone=pc).
// `driverElsewhere` answers as a member whose driver is another machine does (?mock&elsewhere=mini); it has the API at
// its own address, or `apiWhy` says why not (&api=off).
export async function mockApi({ base = "./mock", fetchImpl = fetch, clock = () => Date.now() / 1000, usageChoice = "unasked" as "unasked" | "no", setup = null as string | null, chatBusy = false, chatQueued = false, driverElsewhere = null as string | null, apiWhy = null as string | null, stopped = null as string | null, gone = null as string | null, takenOut = false, waits = null as string | null, length = null as string | null, card = "design", retired = null as string | null } = {}): Promise<Api> {
  const load = async <T,>(name: string): Promise<T> => (await fetchImpl(`${base}/${name}.json`)).json();
  const [status, pool, catalog, plain] = await Promise.all([load<Status>("status"), load<Pool & { machines: Record<string, any> }>("pool"), load<Catalog>("catalog"), load<PoolRecord>("record")]);
  let { record, card: poolCard } = withCard(plain, card);
  const backed = withCard(plain, "nine"); // what the made-up file holds
  const look = (file: string): RecordLook => {
    if (!file.includes("fjotur-record")) throw new ApiError("bad_backup", "not a backup", {}, 400);
    const level = backed.record.level, found = { card: backed.card!, level };
    return structuredClone({ saved_at: clock() - 86400, found, after: { card: { ...backed.card!, name: poolCard?.name ?? backed.card!.name }, level }, adds: poolCard?.months.length !== backed.card!.months.length });
  };
  if (retired) for (const name of Object.keys(pool.models || {})) if (!pool.models![name].why_not) catalog.models[name].retired = { instead: retired };
  const opened = clock();
  const running = Object.values(pool.models || {}).find((m) => !m.why_not && m.context);
  if (length !== null && running) {
    if (length === "room" || length === "hours") {
      // Its hours begin at the next hour but two, whenever this is looked at.
      const from = new Date(opened * 1000); from.setHours(from.getHours() + 2, 0, 0, 0);
      const hours = `${String(from.getHours()).padStart(2, "0")}:00-${String((from.getHours() + 8) % 24).padStart(2, "0")}:00`;
      Object.assign(running, { context: 16384, context_asked: 65536, context_back_at: length === "hours" ? from.getTime() / 1000 : null });
      Object.assign(pool.machines.pc.units["pc.card"], { state: "held", ...(length === "hours" ? { hours, open: false } : {}) });
    } else if (length === "fewer" || length === "both") {
      Object.assign(running, { context: length === "both" ? 16384 : 65536, context_asked: 65536, context_back_at: null, seats_asked: 4 });
    } else if (length === "kept") {
      Object.assign(running, { context: 16384, context_asked: 65536, context_back_at: null, context_for_kept: true });
    } else {
      Object.assign(running, { context: 65536, kept: 0, kept_if: length === "lend" ? null : { seats: 1, kept: 1 } });
      for (const [tokens, c] of Object.entries(running.contexts ?? {})) if (c.fits && (length !== "none" || Number(tokens) > 16384)) c.kept = 0;
    }
  }
  if (running) Object.assign(running, { seats: length === "both" ? 1 : length === "fewer" ? 2 : 3, seat_choices: { 1: { fits: true, kept: length === "lend" ? 0 : running.kept ? 5 : 1 }, ...(length === "seats" ? {} : { 2: { fits: true, kept: running.kept ? 4 : 0 } }), 3: { fits: true, kept: running.kept ?? 0 }, 4: { fits: false, missing: { another_machine: 3.2 * 2 ** 30 } } } });
  // One long gone holds no layers any more: the others have them all.
  if (gone) for (const placed of Object.values(pool.models || {})) {
    const left = (placed.layers ?? []).filter((r) => r.device.split(".")[0] !== gone);
    if (left.length) left[left.length - 1].last = Math.max(...placed.layers!.map((r) => r.last));
    placed.layers = left;
    placed.devices = placed.devices?.filter((d) => d.split(".")[0] !== gone);
  }
  const batches = mockBatches(clock);
  const machineSetup = mockSetup(clock, setup);
  let idleMinutes = 15;
  let chatting = false;
  // The model loads in the first eight seconds, unless a batch is at work, which has had it loaded for hours.
  const loading = () => clock() - opened < 8 && !batches.computing();
  const downloadFrom = new WeakMap<object, number>();
  let busyAnswers = chatBusy ? 1 : 0;
  const fresh = () => {
    const since = clock() - opened;
    for (const placed of Object.values(pool.models || {})) {
      placed.working = chatting || batches.computing();
      // Bytes loaded per unit, as the host reports them: about 300 MB a layer.
      // The first unit takes the whole 8 s, the others 5 s, so one is ready while another still loads.
      const devices = Object.fromEntries((placed.layers || []).map((r, i) => {
        const total = (r.last - r.first + 1) * 3e8;
        const done = Math.min(total, Math.floor((total * since) / (i === 0 ? 8 : 5)));
        return [r.device, { done, total, ready: done >= total }];
      }));
      placed.warmth = loading() ? { state: "warming", since: opened, idle_after_s: idleMinutes * 60, devices, eta_s: 8 - since } : { state: "warm", since: opened + 8, idle_after_s: idleMinutes * 60 };
    }
    // A download moves at 2.5 MB a second from where the file says it stood, so its pace can be shown.
    for (const m of Object.values(pool.machines || {})) for (const roles of Object.values(m.models || {}) as Record<string, any>[]) for (const r of Object.values(roles)) {
      if (r.state !== "downloading") continue;
      if (!downloadFrom.has(r)) downloadFrom.set(r, r.done_bytes);
      r.done_bytes = Math.min(r.total_bytes - 1, Math.round(downloadFrom.get(r)! + since * 2.5e6));
    }
    status.at = clock();
    for (const m of Object.values(pool.machines || {})) if (!m.offline_in_mock) m.reported_at = clock();
    if (gone && pool.machines?.[gone]) pool.machines[gone].reported_at = opened - 2 * 24 * 3600;
    if (stopped !== null) {
      const names = stopped.split(",");
      const why = { code: "below_keep" as const, short_gib: 0.6 };
      const room = waits === "room" || (waits !== null && waits !== "closing" && status.yield!.memory!.keep_free_gib === (waits === "slow" ? 1.5 : 2));
      const said = waits === null ? { back_after_s: Math.max(0, 840 - Math.round(since)), why, lacks_gib: 1.3 }
        : { not_started: true, back_after_s: 0, why, lacks_gib: room ? 0 : 1.3, shortage: room ? null
          : { available_gib: 3.6, lacks_gib: 1.3, keep_free_gib: waits === "closing" ? null : waits === "slow" ? 1.5 : 2, effect: waits === "closing" ? null : waits === "slow" ? "slow" as const : "stops" as const, closing_helps: true, unfit: false } };
      for (const name of names) if (pool.machines?.[name]) pool.machines[name].aside = { units: [], ...said };
      if (names.includes(status.machine)) {
        status.yielding = { held: true, why: "0.6 GiB short of what the owner keeps", for: "memory" };
        Object.assign(status.yield!.memory!, { short: waits !== null && !said.lacks_gib ? null : why, available_gib: waits === null ? 12.2 : 3.6, stepped_aside: { [`${status.machine}.gpu`]: { for_s: Math.round(since), ...said } } });
      }
      for (const [name, placed] of Object.entries(pool.models || {})) if (!placed.why_not) pool.models![name] = { why_not: "no device has come yet", devices: [], layers: [], contexts: {} };
    }
  };
  let key = "fj-mock-0000000000007f2a";
  const usage: Usage = { version: 1, choice: usageChoice, chosen_version: usageChoice === "no" ? 1 : null, preview: MOCK_USAGE, sent: [] };
  const endpoint = () => ({ url: "http://127.0.0.1:47312/v1", key });
  return {
    status: async () => (fresh(), structuredClone(driverElsewhere ? { ...status, driver: false } : status)),
    pool: async () => takenOut ? { noPool: "taken_out", driver: driverElsewhere } : (fresh(), structuredClone(driverElsewhere ? { ...pool, api_on: undefined } : pool)),
    catalog: async () => structuredClone(catalog),
    endpoint: async () => {
      return driverElsewhere && apiWhy ? { why: apiWhy, said: apiWhy } : endpoint();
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
    // A download goes to every machine that would run the model, and on by itself (``fresh``); taken away, it ends.
    downloadModel: async (name) => {
      const total = catalog.models?.[name]?.whole?.size ?? 2 ** 30;
      for (const m of [status, ...Object.values(pool.machines)]) (m.models ??= {})[name] ??= { whole: { state: "downloading", done_bytes: 0, total_bytes: total } } as never;
      return { models: Object.keys(pool.models ?? {}), restarting: false };
    },
    removeModel: async (name) => {
      for (const m of [status, ...Object.values(pool.machines)]) delete m.models?.[name];
      return { models: Object.keys(pool.models ?? {}), restarting: false };
    },
    // This machine deletes at once; of the others one after a few seconds, and the one that answers questions keeps its own.
    deleteModelFiles: async (name) => {
      const at = clock(), by = status.machine;
      const gone = (m: { models?: Record<string, unknown>; model_files?: Record<string, ModelFiles> }) => {
        const bytes = m.model_files![name].disk_bytes ?? 0;
        delete m.models?.[name];
        m.model_files![name] = { disk_bytes: 0, removal: { state: "done", at, by, freed_bytes: bytes } };
      };
      if (status.model_files?.[name]) gone(status);
      Object.values(pool.machines).filter((m) => m.model_files?.[name] && !m.offline_in_mock).forEach((m, i) => {
        m.model_files[name] = { ...m.model_files[name], removal: { state: "waiting", at, by } };
        setTimeout(() => (i ? gone(m) : (m.model_files[name] = { ...m.model_files[name], removal: { state: "failed", at, by, why: "in_use" } })), 4000 + 3000 * i);
      });
      return {};
    },
    seenFilesGone: async () => (delete status.files_gone, {}),
    // The model is served six seconds after it is asked for; one larger than what is lent is refused, as the host does.
    loadAhead: async (model) => ({ model, state: "warm" }),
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
    setSeats: async (model, seats) => {
      const placed = pool.models![model], choice = placed.seat_choices?.[String(seats ?? 3)];
      if (!choice?.fits) throw new ApiError("does_not_fit", "that many at once do not fit", {}, 409);
      Object.assign(placed, { seats: seats ?? 3, seats_asked: seats, kept: choice.kept });
      return { model, seats, restarting: seats === null };
    },
    letAsk: async (machine, on) => {
      pool.api_on = [...(pool.api_on ?? []).filter((m) => m !== machine), ...(on ? [machine] : [])];
      return { machine, on };
    },
    newKey: async () => ((key = `fj-mock-${Math.random().toString(16).slice(2, 18)}`), endpoint()),
    removeMachine: async (machine) => {
      delete pool.machines?.[machine];
      return { machine, removed: true };
    },
    rename: async (machine, displayName) => {
      const shown = displayName.trim() || null;
      // The real pool lists the driver too, with its version; the made-up one starts without it.
      const report = (pool.machines ||= {})[machine] ||= { version: pool.version };
      if (shown) report.display_name = shown;
      else delete report.display_name;
      return { machine, display_name: shown };
    },
    chat: async ({ onToken, onThinking, onBefore, onProgress, thinking, signal }) => {
      // Asked to (?mock&busy), the first question finds the pool busy with a batch, back in 12 s.
      if (busyAnswers > 0) {
        busyAnswers -= 1;
        throw new ApiError("busy", "the pool is busy with a batch", { retry_after: 12 }, 503);
      }
      // Like the real front, the first word waits until the model has loaded.
      while (loading() && !signal?.aborted) await new Promise((r) => setTimeout(r, 200));
      chatting = true;
      for (let ahead = chatQueued ? 2 : -1; ahead >= 0 && !signal?.aborted; ahead -= 1) {
        onBefore?.({ kind: "queued", ahead });
        await new Promise((r) => setTimeout(r, 4000));
      }
      // The prompt is read 512 at a time, and as the host does, that it begins is said, then each piece but the last.
      const total = chatQueued ? 12310 : 4022;
      for (let done = 0; done < total && !signal?.aborted; done += 512) {
        onBefore?.({ kind: "reading", reading: { done, total } });
        await new Promise((r) => setTimeout(r, chatQueued ? 1500 : 400));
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
      chatting = false;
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
    recordCard: async () => structuredClone(poolCard),
    recordBackup: async () => {
      if (poolCard) poolCard.backup_saved = poolCard.this_month;
      return JSON.stringify({ format: "fjotur-record", version: 1 });
    },
    lookAtBackup: async (file) => look(file),
    putBackup: async (file) => {
      const { after } = look(file);
      record = { ...backed.record };
      poolCard = after.card;
      return { card: structuredClone(poolCard) };
    },
    namePool: async (name) => {
      poolCard!.name = name.trim() || null;
      return { card: structuredClone(poolCard!) };
    },
    batches: () => batches.list(),
    batch: (id) => batches.get(id),
    batchResults: (id) => batches.results(id),
    submitBatch: (nb) => batches.submit(nb),
    retryBatch: (id) => batches.retry(id),
    retryDraft: (id, instruction) => batches.draft(id, instruction),
    startPlan: (plan) => batches.start(plan),
    plan: (id) => batches.plan(id),
    cancelBatch: (id) => batches.cancel(id),
    exportBatch: async (id) => ({ name: `${id}.txt`, data: new Blob(["made up"]) }),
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
