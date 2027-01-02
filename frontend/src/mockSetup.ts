// A made-up machine with no pool, for working on the setup screen without one (?mock&setup=<case>). The cases are the
// ones docs/web-api.md lists: no_pool, no_pool_tight (8 GB, and little of it free), short (8 GB, where keeping less is enough), just (enough to start, not to go on), closing (where only closing programs is), freed (some are closed after 6 seconds), unfit (4 GB, too little whatever is done), refused (after 3 seconds the host refuses to say how it stands), counting (6 GB, what it lends known after 3 seconds; counting_long: after 15), no_network, starting, downloading, measuring, failed, held, held_memory, cannot_join, disk_off, member, or amd: no_pool with a card not used yet; without a case
// the machine already drives a pool and the page shows its usual screens.
import { ApiError } from "./api";
import type { Creating, NewPool, Setup, ShortHere } from "./host";

const GIB = 2 ** 30;
const TAKEN_STOCK_S = 2; // the first time, the engine is built to know what this machine can run
// After "create": the host restarts as a driver (and cannot be reached for a moment), downloads, measures, is ready.
const STARTING_S = 4;
const UNREACHABLE_S = [1, 3];
const DOWNLOAD_S = 8;
const COMING_S = 1.5;
const MEASURING_S = 4;

export function mockSetup(clock: () => number, start: string | null) {
  let held = ["starting", "downloading", "measuring", "failed", "held", "held_memory", "cannot_join", "disk_off"].includes(start ?? "");
  let stage: Setup["stage"] = start === null ? "driver" : start === "member" ? "member" : held ? "creating" : "no_pool";
  let since = clock();
  let keepFree: number | null = null;
  let chosen = "Qwen/Qwen2.5-1.5B-Instruct";
  const base: Setup = {
    stage,
    machine: { name: "mbp", system: "Darwin", memory_total_gib: 16, available_gib: 9, ...(start === "amd" ? { unused: [{ kind: "amd", model: "AMD Radeon RX 9060 XT", memory_total_bytes: 17095983104 }] } : {}) },
    memory: { keep_free_default_gib: 4, keep_free_gib: null, lend_at_most_gib: null, lendable_now_gib: 5, cards_gib: 0 },
    network: start === "no_network"
      ? { ready: false, problems: [{ code: "local_network_denied", message: "macOS does not let Fjotur look for devices on the local network" }] }
      : { ready: true, problems: [] },
    // The catalog's own, with what the host works out for a computer of 16 GB that has only its processor. Qwen4 needs less
    // than it downloads: a part of it is read from the disk as it is asked for. Lending 5 GiB, this machine is under what
    // Qwen3.5-4B needs.
    models: [
      { name: "Qwen/Qwen2.5-0.5B-Instruct", short: "Qwen2.5-0.5B", size_gib: 0.6, needs_gib: 1.5, fits_here: true, downloaded: false, default: false },
      { name: "Qwen/Qwen2.5-1.5B-Instruct", short: "Qwen2.5-1.5B", size_gib: 1.7, needs_gib: 2.7, fits_here: true, downloaded: false, default: true },
      { name: "Qwen/Qwen3.5-4B", short: "Qwen3.5-4B", size_gib: 4.6, needs_gib: 5.8, fits_here: false, shortage: { available_gib: 9, lacks_gib: 1.5, keep_free_gib: 2.5, effect: "stops", closing_helps: true, unfit: false }, downloaded: false, default: false },
      { name: "Qwen/Qwen2.5-14B-Instruct", short: "Qwen2.5-14B", size_gib: 13.8, needs_gib: 15.9, fits_here: false, downloaded: false, default: false },
      { name: "Qwen/Qwen2.5-32B-Instruct", short: "Qwen2.5-32B", size_gib: 30.6, needs_gib: 34.5, fits_here: false, downloaded: false, default: false },
      { name: "Qwen/Qwen3.6-35B-A3B", short: "Qwen3.6-35B-A3B", size_gib: 20.5, needs_gib: 23.3, fits_here: false, downloaded: false, default: false },
      { name: "Qwen/Qwen3.8-27B", short: "Qwen3.8-27B", size_gib: 19.2, needs_gib: 21.8, fits_here: false, downloaded: false, default: false },
      { name: "Qwen/Qwen4-35B-A3B", short: "Qwen4-35B-A3B", size_gib: 28.3, needs_gib: 20.4, fits_here: false, downloaded: false, default: false },
      { name: "Qwen/Qwen4-35B-A3B-4bit", short: "Qwen4-35B-A3B-4bit", size_gib: 35.6, needs_gib: 25.8, fits_here: false, downloaded: false, default: false },
      { name: "ornith-ai/Ornith-1.5-35B-A3B", short: "Ornith-1.5-35B-A3B", size_gib: 20.9, needs_gib: 23.7, fits_here: false, downloaded: false, default: false },
    ],
    creating: null,
  };

  if (start === "no_pool_tight") {
    base.machine = { ...base.machine, memory_total_gib: 8, available_gib: 2.9 };
    base.memory.lendable_now_gib = 0;
    for (const m of base.models) Object.assign(m, { fits_here: false, shortage: m.size_gib < 1 ? { available_gib: 2.9, lacks_gib: 2.6, keep_free_gib: null, effect: null, closing_helps: true, unfit: false } : null, default: m.size_gib < 1 });
  }

  // Where the smallest model lacks some memory: `shortage` is what the host would say of it.
  const shortOf = (total: number, available: number, shortage: ShortHere) => {
    base.machine = { ...base.machine, memory_total_gib: total, available_gib: available };
    base.memory.lendable_now_gib = 0;
    for (const m of base.models) Object.assign(m, { fits_here: false, default: m.size_gib < 1, shortage: m.size_gib < 1 ? shortage : null });
  };
  if (start === "short") shortOf(8, 3.6, { available_gib: 3.6, lacks_gib: 1.9, keep_free_gib: 2, effect: "stops", closing_helps: true, unfit: false });
  if (start === "just") {
    shortOf(8, 5.4, { available_gib: 5.4, lacks_gib: 0.6, keep_free_gib: 3, effect: "stops", closing_helps: true, unfit: false });
    base.memory.lendable_now_gib = 1.4;
    for (const m of base.models) if (m.shortage) Object.assign(m, { starts_gib: 1.2, needs_gib: 2 });
  }
  if (start === "short_slow") shortOf(8, 3.1, { available_gib: 3.1, lacks_gib: 2.4, keep_free_gib: 1.5, effect: "slow", closing_helps: true, unfit: false });
  if (start === "closing" || start === "freed") shortOf(8, 2.6, { available_gib: 2.6, lacks_gib: 2.9, keep_free_gib: null, effect: null, closing_helps: true, unfit: false });
  if (start === "unfit") shortOf(4, 1.9, { available_gib: 1.9, lacks_gib: 3.6, keep_free_gib: null, effect: null, closing_helps: false, unfit: true });

  if (start?.startsWith("counting")) {
    base.machine = { ...base.machine, memory_total_gib: 6, available_gib: 5 };
    base.memory = { ...base.memory, keep_free_default_gib: 2.5, lendable_now_gib: 2.5 };
    for (const m of base.models) Object.assign(m, { fits_here: m.size_gib < 1, default: m.size_gib < 1 });
  }
  const opened = clock();
  const freed = () => {
    if (start !== "freed" || clock() - opened < 6) return;
    base.machine.available_gib = 6.4;
    base.memory.lendable_now_gib = 2.4;
    for (const m of base.models) if (m.shortage) Object.assign(m, { fits_here: true, shortage: null });
  };
  const uncounted = () => clock() - opened < (start === "counting" ? 3 : start === "counting_long" ? 15 : 0);
  // As a host that has just started says it: the default for any machine, and that nothing fits beside it.
  const guessed = (): Partial<Setup> => ({ memory: { ...base.memory, keep_free_gib: keepFree, keep_free_default_gib: 4, lendable_now_gib: 1, cards_gib: null }, models: base.models.map((m) => ({ ...m, fits_here: false })) });

  function creating(): Creating | null {
    const model = base.models.find((m) => m.name === chosen)!;
    const total = Math.round(model.size_gib * GIB);
    const at = clock() - since;
    if (held) {
      // A case held still, for looking at one step.
      const step = start === "failed" || start === "disk_off" ? "downloading" : start?.startsWith("held") ? "measuring" : start === "cannot_join" ? "starting" : (start as Creating["step"]);
      const error = start === "failed" ? { code: "download_failed", error: "could not reach huggingface.co" }
        : start === "disk_off" ? { code: "disk_disconnected", error: "/models/x.npz is a link to a disk that is not connected" }
        : start === "held" ? { code: "held", for: "full_screen", error: "a full-screen app is in front" }
        : start === "held_memory" ? { code: "held", for: "memory", error: "short of memory" }
        : start === "cannot_join" ? { code: "cannot_join", error: "mbp.cpu: refused: the name is longer than 64 characters" } : null;
      return { model: chosen, step, done_bytes: Math.round(total * 0.43), total_bytes: total, error, started_at: since, step_for_s: Math.floor(at), ...(start === "starting" ? { doing: "building" } : start === "measuring" ? { doing: "layers" } : {}) };
    }
    const step_for_s = (from: number) => Math.floor(at - from);
    if (at < STARTING_S) return { model: chosen, step: "starting", error: null, started_at: since, step_for_s: step_for_s(0), ...(at < TAKEN_STOCK_S ? { doing: "building" } : {}) };
    if (at < STARTING_S + DOWNLOAD_S) {
      const done = Math.round((total * (at - STARTING_S)) / DOWNLOAD_S);
      return { model: chosen, step: "downloading", done_bytes: done, total_bytes: total, error: null, started_at: since, step_for_s: step_for_s(STARTING_S) };
    }
    const there = STARTING_S + DOWNLOAD_S; // the files are; the host says it is starting until its devices have come
    if (at < there + COMING_S) return { model: chosen, step: "starting", error: null, started_at: since, step_for_s: step_for_s(there) };
    if (at < there + COMING_S + MEASURING_S) return { model: chosen, step: "measuring", error: null, started_at: since, step_for_s: step_for_s(there + COMING_S), doing: "layers" };
    stage = "ready";
    return null;
  }

  return {
    read: async (): Promise<Setup> => {
      if (start === "refused" && clock() - opened > 3) throw new ApiError("refused_for_now", "a made-up refusal", {}, 403);
      freed();
      const at = clock() - since;
      if (stage === "creating" && !held && at > UNREACHABLE_S[0] && at < UNREACHABLE_S[1]) {
        throw new ApiError("unreachable", "the host is restarting as the pool's driver");
      }
      const now = stage === "creating" ? creating() : null;
      if (stage !== "no_pool") return { stage, machine: { name: base.machine.name }, models: [] as Setup["models"], creating: now } as Setup; // as the host says it: nothing else
      const memory = { ...base.memory, keep_free_gib: keepFree };
      return structuredClone({ ...base, stage, memory, creating: now, ...(uncounted() ? guessed() : {}) });
    },
    create: async (pool: NewPool): Promise<{ stage: string }> => {
      if (stage !== "no_pool" && !(stage === "creating" && held)) throw new ApiError("pool_exists", "this machine already has a pool", { stage }, 409);
      if (!base.models.some((m) => m.name === pool.model)) throw new ApiError("unknown_model", `no model ${pool.model}`, {}, 404);
      // Free are 2.94 GiB, said as 2.9, and it takes 1.45, said as 1.5: what the page cannot tell apart, the host turns away.
      if (start === "no_pool_tight" && (pool.keep_free_gib ?? 4) > 1.49) throw new ApiError("does_not_fit", "a little too much is kept", { short_gib: 0.1, needs_gib: 1.5, shortage: { ...base.models[0].shortage!, lacks_gib: 0.1 } }, 409);
      const shortage = base.models.find((m) => m.name === pool.model)!.shortage;
      if (shortage && !pool.anyway && (pool.keep_free_gib ?? base.memory.keep_free_default_gib!) > (shortage.keep_free_gib ?? 0)) throw new ApiError("does_not_fit", "too little is free", { short_gib: shortage.lacks_gib, needs_gib: 1.5, shortage, can_anyway: start === "just" }, 409);
      chosen = pool.model;
      keepFree = pool.keep_free_gib ?? null;
      stage = "creating";
      since = clock();
      held = false; // "try again" from a held case runs the whole way
      return { stage: "creating" };
    },
  };
}
