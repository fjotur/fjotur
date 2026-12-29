// A made-up machine with no pool, for working on the setup screen without one (?mock&setup=<case>). The cases are the
// ones docs/web-api.md lists: no_pool, no_network, starting, downloading, measuring, failed, held, held_memory, cannot_join, member; without a case
// the machine already drives a pool and the page shows its usual screens.
import { ApiError } from "./api";
import type { Creating, NewPool, Setup } from "./host";

const GIB = 2 ** 30;
// After "create": the host restarts as a driver (and cannot be reached for a moment), downloads, measures, is ready.
const STARTING_S = 4;
const UNREACHABLE_S = [1, 3];
const DOWNLOAD_S = 8;
const MEASURING_S = 4;

export function mockSetup(clock: () => number, start: string | null) {
  let held = ["starting", "downloading", "measuring", "failed", "held", "held_memory", "cannot_join"].includes(start ?? "");
  let stage: Setup["stage"] = start === null ? "driver" : start === "member" ? "member" : held ? "creating" : "no_pool";
  let since = clock();
  let keepFree: number | null = null;
  let chosen = "Qwen/Qwen2.5-1.5B-Instruct";
  const base: Setup = {
    stage,
    machine: { name: "mbp", system: "Darwin", memory_total_gib: 16, available_gib: 7.2 },
    memory: { keep_free_default_gib: 4, keep_free_gib: null, lend_at_most_gib: null, lendable_now_gib: 3.2, cards_gib: 0 },
    network: start === "no_network"
      ? { ready: false, problems: [{ code: "local_network_denied", message: "macOS does not let Fjotur look for devices on the local network" }] }
      : { ready: true, problems: [] },
    models: [
      { name: "Qwen/Qwen2.5-1.5B-Instruct", short: "Qwen2.5-1.5B", size_gib: 1.6, needs_gib: 2.1, fits_here: true, downloaded: false, default: true },
      // Lending 3.2 GiB, this machine is under the 7 GiB at which Qwen3.5-4B becomes the default.
      { name: "Qwen/Qwen3.5-4B", short: "Qwen3.5-4B", size_gib: 4.5, needs_gib: 4.9, fits_here: false, downloaded: false, default: false },
      { name: "Qwen/Qwen2.5-14B-Instruct", short: "Qwen2.5-14B", size_gib: 14.8, needs_gib: 15.6, fits_here: false, downloaded: false, default: false },
      { name: "Qwen/Qwen4-35B-A3B", short: "Qwen4-35B-A3B", size_gib: 29.6, needs_gib: 20.1, fits_here: false, downloaded: false, default: false },
    ],
    creating: null,
  };

  function creating(): Creating | null {
    const model = base.models.find((m) => m.name === chosen)!;
    const total = Math.round(model.size_gib * GIB);
    const at = clock() - since;
    if (held) {
      // A case held still, for looking at one step.
      const step = start === "failed" ? "downloading" : start?.startsWith("held") ? "measuring" : start === "cannot_join" ? "starting" : (start as Creating["step"]);
      const error = start === "failed" ? { code: "download_failed", error: "could not reach huggingface.co" }
        : start === "held" ? { code: "held", for: "full_screen", error: "a full-screen app is in front" }
        : start === "held_memory" ? { code: "held", for: "memory", error: "short of memory" }
        : start === "cannot_join" ? { code: "cannot_join", error: "mbp.cpu: refused: the name is longer than 64 characters" } : null;
      return { model: chosen, step, done_bytes: Math.round(total * 0.43), total_bytes: total, error, started_at: since };
    }
    if (at < STARTING_S) return { model: chosen, step: "starting", error: null, started_at: since };
    if (at < STARTING_S + DOWNLOAD_S) {
      const done = Math.round((total * (at - STARTING_S)) / DOWNLOAD_S);
      return { model: chosen, step: "downloading", done_bytes: done, total_bytes: total, error: null, started_at: since };
    }
    if (at < STARTING_S + DOWNLOAD_S + MEASURING_S) return { model: chosen, step: "measuring", error: null, started_at: since };
    stage = "ready";
    return null;
  }

  return {
    read: async (): Promise<Setup> => {
      const at = clock() - since;
      if (stage === "creating" && !held && at > UNREACHABLE_S[0] && at < UNREACHABLE_S[1]) {
        throw new ApiError("unreachable", "the host is restarting as the pool's driver");
      }
      const now = stage === "creating" ? creating() : null;
      if (stage !== "no_pool") return { stage, machine: { name: base.machine.name }, models: [] as Setup["models"], creating: now } as Setup; // as the host says it: nothing else
      const memory = { ...base.memory, keep_free_gib: keepFree };
      return structuredClone({ ...base, stage, memory, creating: now });
    },
    create: async (pool: NewPool): Promise<{ stage: string }> => {
      if (stage !== "no_pool" && !(stage === "creating" && held)) throw new ApiError("pool_exists", "this machine already has a pool", { stage }, 409);
      if (!base.models.some((m) => m.name === pool.model)) throw new ApiError("unknown_model", `no model ${pool.model}`, {}, 404);
      chosen = pool.model;
      keepFree = pool.keep_free_gib ?? null;
      stage = "creating";
      since = clock();
      held = false; // "try again" from a held case runs the whole way
      return { stage: "creating" };
    },
  };
}
