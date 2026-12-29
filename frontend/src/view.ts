// What the pages show, worked out from what the host reports. No I/O and no React here: given this machine's status,
// the driver's pool view (or null on a member), the catalog and the time, it returns plain objects the pages draw.
// Fields the host does not report yet come out null, and the pages leave them out.
import type { BadgeId, Catalog, LayerRange, PlacedModel, MachineReport, ModelRoles, Pool, PoolRecord, RecordEvent, ReplyExtra, Status, Unit, JobsNow, HeldFor, MemoryShort, Warmth, WarmthState, NetworkLink, Batch, BatchPiece, BatchShape, WaitReason, CommandPlan, Setup, ServeChange } from "./host";

export const STALE_SECONDS = 45; // a machine that has not reported for longer is shown as last known

export type MachineStateName = "offline" | "paused" | "yielded" | "stalled" | "computing" | "jobs" | "downloading" | "loaded" | "idle";

export interface ModelOnMachine {
  state: string;
  pct: number | null;
  error: string | null;
  noRoom: boolean;
  missingBytes: number | null;
  doneBytes?: number; // downloading: over all its roles
  totalBytes?: number;
}

export interface UnitView {
  name: string;
  kind: string | null; // nvidia, mac, cpu
  hardware: string | null; // the model, shortened (RTX 4070 Ti, M4)
  commands: boolean; // lent to command jobs, not to a model's layers: the same processor, a different use
  state: string;
  waitingFor: string | null;
  lentBytes: number | null;
  jobs: { running: number; queued: number; usedBytes: number | null } | null; // command jobs on it now; null when not said
  computing: boolean; // holds layers of a model that is answering a request now
  loaded: boolean; // holds layers of a loaded model, working or not
}

export interface MachineView {
  name: string; // the machine's own name: the key everything else uses
  label: string; // what the person sees: the name someone gave it, else its own
  own: boolean;
  stale: boolean;
  reportedAt: number | null;
  paused: boolean;
  held: boolean;
  heldFor: HeldFor | null;
  supplier: boolean; // lent in by someone else: runs nothing that holds what is asked, so its units wait
  units: UnitView[];
  models: Record<string, ModelOnMachine>;
  diskFree: number | null;
  computing: boolean; // answering a request now
  runningJobs: boolean; // a unit lent to command jobs is running one now
  loaded: boolean; // holds part of a loaded model, working or not
  state: MachineStateName;
  lentBytes: number | null;
  network: NetworkLink | null;
}

export interface ModelView {
  name: string;
  layers: number;
  size: number | null; // what its weights take in memory
  ready: string[];
  downloading: (ModelOnMachine & { machine: string }) | null;
  failed: (ModelOnMachine & { machine: string }) | null;
  different: boolean; // this machine's app has other files for it than the pool's: it must be updated first
  running: boolean;
  onlyServed: boolean; // what the pool serves and nothing else, laid out or not: there is nothing to switch to it
  whyNot: string | null;
  // What would make it fit: the machine that has the least to add, or else one more machine, rounded up to half a GB.
  short: { machine: string; bytes: number } | { machine: null; bytes: number } | null;
  devices: string[];
  layerRanges: LayerRange[] | null;
  warmth: WarmthView | null;
  thinking: "optional" | "always" | null;
  measuring: { etaS: number | null } | null;
  // The pool is being switched to this model, or could not be and serves the one before again.
  switching: { state: "loading" } | { state: "went_back"; to: string; reason: WentBackReason | null } | null;
  context: number | null;
  kept: number | null; // answered conversations kept now
  // The lengths that may be chosen, shortest first: how many requests each serves at once and how many answered
  // conversations it keeps, or what it is short of.
  contexts: { tokens: number; fits: boolean; seats: number | null; kept: number | null; short: ModelView["short"]; fileMost: number | null; why: string | null }[];
  // Whether the pool's own layout puts it on the devices here at the context chosen for it (or the one the pool
  // chose): null where the pool has not weighed it, which is every model it does not serve.
  fits: boolean | null;
  // Where it does not fit: the least that would make it fit, unrounded (the smallest one machine would have to lend
  // more, else what one more machine would have to lend). Null where it fits or nothing says.
  shortfall: number | null;
  // Served: what its layout takes on all its devices together, its weights and its context; null where not said.
  placedBytes: number | null;
}

export interface WarmthView {
  state: WarmthState;
  progress: number | null; // 0..100 over the devices that report, null when none does
  etaS: number | null;
  coldInS: number | null; // while cooling: seconds until it lets go
  idleAfterS: number | null;
  devices: Record<string, { done: number | null; total: number | null; ready?: boolean }>;
}

export type UnitLoad = { ready: true } | { ready: false; pct: number | null };

// How far one device has come while its model loads: done when it says so, else its share of bytes when told.
export function unitLoad(d: { done: number | null; total: number | null; ready?: boolean }): UnitLoad {
  if (d.ready) return { ready: true };
  return { ready: false, pct: d.done != null && d.total ? percent(d.done, d.total) : null };
}

// How far a model has loaded, across every device that says: the blocks done over the blocks to load.
export function warmthView(w: Warmth | undefined, now: number): WarmthView | null {
  if (!w) return null;
  const parts = Object.values(w.devices || {}).filter((d) => d.done != null && d.total);
  const total = parts.reduce((n, d) => n + (d.total || 0), 0);
  const done = parts.reduce((n, d) => n + Math.min(d.done || 0, d.total || 0), 0);
  return {
    state: w.state,
    progress: total ? Math.floor((done / total) * 100) : null,
    etaS: w.eta_s ?? null,
    coldInS: w.state === "cooling" && w.cold_at ? Math.max(0, w.cold_at - now) : null,
    idleAfterS: w.idle_after_s ?? null,
    devices: w.devices || {},
  };
}

function percent(done: number, total: number): number | null {
  if (!total) return null;
  return Math.max(0, Math.min(100, Math.floor((done / total) * 100)));
}

const WORST_FIRST = ["failed", "different", "downloading", "waiting", "unknown", "ready"];

// One model on one machine, over its roles: as far along as its least ready role.
export function modelState(roles: ModelRoles | undefined): ModelOnMachine {
  const entries = Object.values(roles || {});
  if (!entries.length) return { state: "unknown", pct: null, error: null, noRoom: false, missingBytes: null };
  let worst = entries[0];
  for (const e of entries) if (WORST_FIRST.indexOf(e.state) < WORST_FIRST.indexOf(worst.state)) worst = e;
  const done = entries.reduce((n, e) => n + (e.done_bytes || 0), 0);
  const total = entries.reduce((n, e) => n + (e.total_bytes || 0), 0);
  return {
    state: worst.state || "unknown",
    pct: worst.state === "downloading" ? percent(done, total) : null,
    ...(worst.state === "downloading" ? { doneBytes: done, totalBytes: total } : {}),
    error: worst.error || null,
    noRoom: Boolean(worst.no_room),
    missingBytes: worst.no_room && worst.total_bytes ? worst.total_bytes - (worst.done_bytes || 0) : null,
  };
}

// The state one machine is shown in, the most telling first.
export function machineState(m: { stale: boolean; paused: boolean; held: boolean; unitStates: string[]; computing: boolean; runningJobs?: boolean; downloading: boolean; loaded?: boolean }): MachineStateName {
  if (m.stale) return "offline";
  if (m.paused) return "paused";
  if (m.held) return "yielded";
  if (m.unitStates.some((s) => s === "failed" || s === "gave up" || s === "gave_up")) return "stalled";
  if (m.computing) return "computing";
  if (m.runningJobs) return "jobs";
  if (m.downloading) return "downloading";
  if (m.loaded) return "loaded";
  return "idle";
}

// Which devices hold a loaded (or loading) model, and which of those are answering a request now. A model that is
// placed but let go (cold) holds nothing. Loaded is not working: a model stays loaded for minutes after its last
// request, so only the pool's own word that a request is under way counts as computing. Where the pool says who holds
// which layers, that is who is in use: a device the model may use but holds none of it has nothing to work on.
function devicesInUse(pool: Pool | null): { holding: Set<string>; working: Set<string> } {
  const holding = new Set<string>();
  const working = new Set<string>();
  for (const m of Object.values(pool?.models || {})) {
    if (m.warmth?.state === "cold") continue;
    for (const d of m.layers ? m.layers.map((r) => r.device) : m.devices || []) {
      if (d === null) continue;
      holding.add(d);
      if (m.working) working.add(d);
    }
  }
  return { holding, working };
}

// The words around a model name that say nothing to the person: the maker said twice, trade marks, the clock speed.
const MODEL_NOISE = [/\b\d+(st|nd|rd|th) Gen\b/gi, /\((R|TM)\)/gi, /\bNVIDIA\b/gi, /\bGeForce\b/gi, /^Apple\s+/i, /\bCPU\b.*$/i, /\bProcessor\b/gi, /\s+@.*$/, /\b\d+-Core\b/gi];

// A card or processor as the page writes it: "NVIDIA GeForce RTX 4070 Ti" is "RTX 4070 Ti", "Apple M4 Pro" is "M4 Pro".
export function shortModel(model: string | null | undefined): string | null {
  if (!model) return null;
  let s = model;
  for (const noise of MODEL_NOISE) s = s.replace(noise, " ");
  s = s.replace(/\s+/g, " ").trim();
  return s || model.trim();
}

// What each unit is called on screen: its hardware, numbered when one machine has two of the same. A unit lent to
// command jobs is called by that use: it is the same processor as the machine's processor unit, not a second one.
export function unitLabels(list: UnitView[], kindName: (kind: string) => string): string[] {
  const base = list.map((u) => u.commands ? kindName("commands") : u.hardware ?? (u.kind ? kindName(u.kind) : u.name.split(".").pop() ?? u.name));
  const seen: Record<string, number> = {};
  return base.map((b) => {
    if (base.filter((x) => x === b).length < 2) return b;
    seen[b] = (seen[b] ?? 0) + 1;
    return `${b} #${seen[b]}`;
  });
}

function units(map: Record<string, Unit> | undefined, busy: ReturnType<typeof devicesInUse>, hardware: (name: string) => { kind?: string; model?: string; jobs?: JobsNow | null } = () => ({})): UnitView[] {
  return Object.entries(map || {}).map(([name, u]) => {
    const known = { ...hardware(name), ...(u.kind ? { kind: u.kind } : {}), ...(u.model ? { model: u.model } : {}) };
    const jobs = u.jobs ?? known.jobs ?? null;
    return {
      // This machine's own list says what it lends, not whether it lends it now: the pool's report says that (a unit
      // closed outside its hours is "held" there).
      name, kind: known.kind ?? null, hardware: shortModel(known.model), commands: u.does === "commands", state: u.state || (known as { state?: string }).state || "running", waitingFor: u.waiting_for || null, lentBytes: u.memory_bytes ?? null,
      jobs: jobs ? { running: jobs.running || 0, queued: jobs.queued || 0, usedBytes: jobs.memory_bytes ?? null } : null,
      computing: busy.working.has(name), loaded: busy.holding.has(name),
    };
  });
}

function labelOf(name: string, report: MachineReport | undefined): string {
  return report?.display_name?.trim() || name;
}

function modelsOn(map: Record<string, ModelRoles> | undefined): Record<string, ModelOnMachine> {
  return Object.fromEntries(Object.entries(map || {}).map(([name, roles]) => [name, modelState(roles)]));
}

type Partial = Omit<MachineView, "state" | "lentBytes" | "runningJobs">;

function own(status: Status, pool: Pool | null, now: number): Partial {
  const report = pool?.machines?.[status.machine];
  // This machine's own report says what each unit is; the pool's copy says it too once the driver has it.
  const list = units(status.lent, devicesInUse(pool), (name) => ({ ...report?.units?.[name], ...status.lendable?.[name.slice(status.machine.length + 1)] }));
  return {
    name: status.machine,
    label: labelOf(status.machine, report),
    own: true,
    stale: now - (status.at || 0) > STALE_SECONDS,
    reportedAt: status.at ?? null,
    paused: Boolean(status.paused),
    held: Boolean(status.yielding?.held),
    heldFor: status.yielding?.held ? status.yielding.for ?? null : null,
    supplier: status.role === "supplier",
    units: list,
    models: modelsOn(status.models),
    diskFree: status.disk_free_bytes ?? null,
    network: status.network ?? null,
    computing: list.some((u) => u.computing),
    loaded: list.some((u) => u.loaded),
  };
}

function remote(name: string, report: MachineReport, pool: Pool | null, now: number): Partial {
  const list = units(report.units, devicesInUse(pool));
  return {
    name,
    label: labelOf(name, report),
    own: false,
    stale: now - (report.reported_at || 0) > STALE_SECONDS,
    reportedAt: report.reported_at ?? null,
    paused: Boolean(report.paused),
    held: Boolean(report.held),
    heldFor: report.held_for ?? null,
    supplier: report.role === "supplier",
    units: list,
    models: modelsOn(report.models),
    diskFree: report.disk_free_bytes ?? null,
    network: report.network ?? null,
    computing: list.some((u) => u.computing && u.state === "running"),
    loaded: list.some((u) => u.loaded && u.state === "running"),
  };
}

// What this machine can lend, each with how much it lends now (GiB, 0 when none) and the most the page offers.
// Unified-memory machines and processors keep 8 GiB for the system; a card can lend all of its own.
export const KEEP_FOR_SYSTEM = 8 * 2 ** 30;
export interface LendRow { unit: string; kind: string; model: string | null; maxGib: number; lentGib: number }
export function lendRows(status: Status | null): LendRow[] {
  if (!status?.lendable) return [];
  const lent = status.lent || {};
  return Object.entries(status.lendable).map(([unit, l]) => {
    const now = lent[unit] ?? lent[`${status.machine}.${unit}`];
    const keep = l.kind === "nvidia" ? 0 : KEEP_FOR_SYSTEM;
    return {
      unit,
      kind: l.kind,
      model: l.model ?? null,
      maxGib: Math.max(0, Math.floor((l.memory_total_bytes - keep) / 2 ** 30)),
      lentGib: now?.memory_bytes ? Math.round(now.memory_bytes / 2 ** 30) : 0,
    };
  });
}

// Machines that lend something but are paused, yielding or gone: why nothing can run, when nothing can.
export function holding(list: MachineView[]): string[] {
  return list.filter((m) => m.units.length && ["paused", "yielded", "offline"].includes(m.state)).map((m) => m.label);
}

export function machines(status: Status | null, pool: Pool | null, now: number): MachineView[] {
  const list: Partial[] = [];
  if (status) list.push(own(status, pool, now));
  for (const [name, report] of Object.entries(pool?.machines || {})) if (name !== status?.machine) list.push(remote(name, report, pool, now));
  return list.map((m) => {
    const runningJobs = m.units.some((u) => u.commands && (u.jobs?.running ?? 0) > 0);
    return {
    ...m,
    runningJobs,
    state: machineState({
      stale: m.stale,
      paused: m.paused,
      held: m.held,
      unitStates: m.units.map((u) => u.state),
      computing: m.computing,
      runningJobs,
      loaded: m.loaded,
      downloading: Object.values(m.models).some((s) => s.state === "downloading"),
    }),
    // What a model can be placed on: a unit lent to command jobs holds none of a model's layers, and its amount is the
    // room it has now, not an amount set aside.
    lentBytes: m.units.some((u) => !u.commands && u.lentBytes != null) ? m.units.reduce((n, u) => n + (u.commands ? 0 : u.lentBytes || 0), 0) : null,
    };
  });
}

// The state one row of a machine shows: its own work, not that of the machine's other units. A unit lent to command
// jobs says whether it is running one; a model's unit, whether the layers it holds are being computed.
export function unitState(m: MachineView, u: UnitView): MachineStateName {
  if (["offline", "paused", "yielded", "stalled"].includes(m.state)) return m.state;
  if (u.commands) return (u.jobs?.running ?? 0) > 0 ? "jobs" : "idle";
  if (u.computing && m.computing) return "computing";
  return Object.values(m.models).some((s) => s.state === "downloading") ? "downloading" : u.loaded && m.loaded ? "loaded" : "idle";
}

// A name the host has just confirmed for a machine (null: its own name again), with when, in seconds. On a member the
// pool's copy reaches this host some twenty seconds after the driver has the name, so the page shows the confirmed
// name meanwhile; past GIVEN_NAME_HOLD_S the pool's word stands again, so a name given elsewhere is not hidden for long.
export interface GivenName {
  name: string | null;
  at: number;
}
export const GIVEN_NAME_HOLD_S = 45;

export function withGivenNames(list: MachineView[], given: Record<string, GivenName>, now: number): MachineView[] {
  return list.map((m) => {
    const g = given[m.name];
    return g && now - g.at <= GIVEN_NAME_HOLD_S ? { ...m, label: g.name || m.name } : m;
  });
}

function isRunning(placed: PlacedModel | undefined): boolean {
  return Boolean(placed && !placed.why_not && (placed.devices || []).length);
}

const HALF_GB = 2 ** 29;

// A shortfall said to the person: rounded up, so lending what the page says is always enough.
export function shortOf(missing: PlacedModel["missing"]): ModelView["short"] {
  if (!missing) return null;
  const up = (bytes: number) => Math.max(1, Math.ceil(bytes / HALF_GB)) * HALF_GB;
  const lend = Object.entries(missing.lend_more || {}).sort((a, b) => a[1] - b[1])[0];
  if (lend) return { machine: machineOf(lend[0]), bytes: up(lend[1]) };
  if (missing.another_machine != null) return { machine: null, bytes: up(missing.another_machine) };
  return null;
}

// The kinds of reason the page has words for, besides memory being short; another is said as the front said it.
export const WENT_BACK_CODES = ["cannot", "timeout", "starts"];

// Why the pool went back to the model before: a device that would have to lend more (named beside its machine only where
// that machine has others), one more machine, a kind of reason, or else the front's own words. That the devices here
// cannot run it says little by itself, so the front's words go with it.
export type WentBackReason =
  | { kind: "lend"; machine: string; unit: string | null; bytes: number }
  | { kind: "machine"; bytes: number }
  | { kind: "code"; code: string; words: string | null }
  | { kind: "words"; words: string };

export function wentBackReason(change: ServeChange, list: MachineView[]): WentBackReason | null {
  const short = shortOf(change.missing);
  if (short?.machine) {
    const [device] = Object.entries(change.missing?.lend_more || {}).sort((a, b) => a[1] - b[1])[0];
    const others = list.find((m) => m.name === short.machine)?.units.filter((u) => !u.commands) ?? [];
    return { kind: "lend", machine: short.machine, unit: others.length > 1 && others.some((u) => u.name === device) ? device : null, bytes: short.bytes };
  }
  if (short) return { kind: "machine", bytes: short.bytes };
  if (change.code && WENT_BACK_CODES.includes(change.code)) return { kind: "code", code: change.code, words: change.code === "cannot" ? change.why : null };
  return change.why ? { kind: "words", words: change.why } : null;
}

// The least of what would make a model fit, as the placing works it out: bytes, not rounded.
function leastShort(missing: PlacedModel["missing"]): number | null {
  const lend = Object.values(missing?.lend_more || {});
  if (lend.length) return Math.min(...lend);
  return missing?.another_machine ?? null;
}

// The pool's own verdict on a model at its context: the context chosen weighs first, as the page shows it.
function fitOf(placed: PlacedModel | undefined): { fits: boolean | null; shortfall: number | null } {
  if (!placed || placed.measuring) return { fits: null, shortfall: null };
  if (isRunning(placed)) return { fits: true, shortfall: null };
  const chosen = placed.context != null ? placed.contexts?.[String(placed.context)] : undefined;
  if (chosen && !chosen.fits) return { fits: false, shortfall: leastShort(chosen.missing) };
  if (placed.missing) return { fits: false, shortfall: leastShort(placed.missing) };
  return { fits: chosen?.fits ? true : null, shortfall: null };
}

// What a served model's layout takes, over all its devices: null unless every device says.
function placedOf(placed: PlacedModel | undefined): number | null {
  const holds = Object.values(placed?.holds || {});
  if (!isRunning(placed) || !holds.length || holds.some((h) => h.planned_gib == null)) return null;
  return Math.round(holds.reduce((n, h) => n + h.planned_gib! * 2 ** 30, 0));
}

// The catalog's models, with where each is and whether it runs now.
export function models(catalog: Catalog | null, list: MachineView[], pool: Pool | null, change: ServeChange | null = null): ModelView[] {
  return Object.entries(catalog?.models || {}).map(([name, m]) => {
    const where = list.map((mc) => ({ machine: mc.name, ...(mc.models[name] || modelState(undefined)) }));
    const placed = pool?.models?.[name];
    return {
      name,
      layers: m.layers,
      size: m.whole?.in_memory ?? m.whole?.size ?? null,
      ready: where.filter((w) => w.state === "ready").map((w) => w.machine),
      downloading: where.find((w) => w.state === "downloading") || null,
      failed: where.find((w) => w.state === "failed") || null,
      different: list.some((mc) => mc.own && mc.models[name]?.state === "different"),
      running: !placed?.measuring && isRunning(placed),
      onlyServed: placed !== undefined && Object.keys(pool?.models || {}).length === 1,
      whyNot: placed?.measuring ? null : placed?.why_not || null,
      short: placed?.measuring || isRunning(placed) ? null : shortOf(placed?.missing),
      devices: placed?.devices || [],
      layerRanges: placed?.layers || null,
      warmth: warmthView(placed?.warmth, Date.now() / 1000),
      thinking: placed?.thinking ?? null,
      measuring: placed?.measuring ? { etaS: placed.measuring.eta_s ?? null } : null,
      switching: change?.to !== name || change.state === "served" ? null
        : change.state === "loading" ? { state: "loading" } : { state: "went_back", to: change.from, reason: wentBackReason(change, list) },
      context: placed?.context ?? null,
      kept: placed?.kept ?? null,
      contexts: Object.entries(placed?.contexts || {}).map(([tokens, c]) => ({
        tokens: Number(tokens),
        fits: c.fits,
        seats: c.fits ? c.seats ?? null : null,
        kept: c.fits ? c.kept ?? null : null,
        short: c.fits ? null : shortOf(c.missing),
        fileMost: c.fits ? null : c.file_positions ?? null,
        why: c.fits ? null : c.why ?? null,
      })).sort((a, b) => a.tokens - b.tokens),
      // A model the pool went back from for want of memory was weighed too, though it is placed no more. What it was
      // short of was short of what was lent then, which nothing says now: no need is worked out from it.
      ...(!placed && change?.to === name && change.state === "went_back" && shortOf(change.missing) ? { fits: false, shortfall: null } : fitOf(placed)),
      placedBytes: placedOf(placed),
    };
  });
}

// The pool's own model that no device holds, where nothing says how much memory is missing: that devices are still to
// come, or that those here cannot run it, with the front's words. Null for every other model.
export function unplacedLine(m: Pick<ModelView, "whyNot" | "short" | "running">): { key: string; words: string | null } | null {
  if (!m.whyNot || m.short || m.running) return null;
  return /^no device/.test(m.whyNot) ? { key: "m.waitingDevices", words: null } : { key: "serve.why.cannot", words: m.whyNot };
}

// How many answered conversations a model keeps, as a line of the page's words: keeping none has its own, since every
// turn then reads the whole conversation again. Null where the pool does not say.
export function keptLine(kept: number | null): { key: string; vars?: { count: number } } | null {
  if (kept == null) return null;
  return kept > 0 ? { key: "m.kept", vars: { count: kept } } : { key: "m.keptNone" };
}

// Why the host did not switch the model, as a line of the page's words; null for what any change may be refused with.
export function serveRefused(code: string, data: Record<string, unknown>, model: string): { key: string; vars?: Record<string, unknown> } | null {
  if (code === "busy") return { key: "serve.busy" };
  if (code === "not_downloaded") return { key: "serve.notDownloaded", vars: { model: shortName(model) } };
  if (code === "does_not_fit") return { key: "serve.noFit", vars: { model: shortName(model), more: gib(Number(data.short_gib) * 2 ** 30) } };
  return null;
}

export interface Summary {
  devices: number;
  online: number;
  lentBytes: number | null;
  largest: string | null;
}

// The line at the top of the overview: only what is known.
export function summary(list: MachineView[], modelList: ModelView[]): Summary {
  const online = list.filter((m) => m.state !== "offline");
  const lent = lendingNow(list);
  const fits = lent == null ? null : modelList.filter((m) => m.size != null && m.size <= lent * FILLS).sort((a, b) => (b.size || 0) - (a.size || 0))[0] || null;
  // A device is a card, a processor or a machine that lends nothing: the same rows the overview lists under it.
  const devices = list.reduce((n, m) => n + Math.max(1, m.units.length), 0);
  return { devices, online: online.length, lentBytes: lent, largest: fits ? fits.name : null };
}

// What the pool lends to a model's layers now: units that are running, on machines that are on, not paused and not
// held by their owner, and any unit still holding layers of a model it serves. A unit closed outside its hours, or on a
// machine its owner is using, still says what it lends once it is back, and is not counted while it holds nothing.
// Null where a unit counted does not say its amount.
export function lendingNow(list: MachineView[]): number | null {
  let lent = 0;
  for (const m of list) {
    if (m.state === "offline") continue;
    const lending = !["paused", "yielded"].includes(m.state);
    for (const u of m.units) {
      if (u.commands || !(u.loaded || (lending && u.state === "running"))) continue;
      if (u.lentBytes == null) return null;
      lent += u.lentBytes;
    }
  }
  return list.length ? lent : null;
}

// What the pool lends, where the pool itself says who is in it. While the front starts or measures, on a machine that may
// not see the pool, or from a copy gone old, only this machine is known: a share of that would be a wrong number.
export function lentByPool(pool: Pool | null, list: MachineView[]): number | null {
  return pool?.machines === undefined || pool.stale ? null : lendingNow(list);
}

// One cell per layer of the running model: true where this device holds the layer.
export function layerCells(total: number, ranges: LayerRange[] | null, device: string): boolean[] {
  const cells = new Array<boolean>(total).fill(false);
  for (const r of ranges || []) if (r.device === device) for (let i = Math.max(r.first - 1, 0); i < r.last && i < total; i++) cells[i] = true;
  return cells;
}

// A model's layers as runs, in order: which unit holds each run (null where none is placed yet).
export function layerRuns(total: number, ranges: LayerRange[] | null): { device: string | null; first: number; last: number }[] {
  const owner = new Array<string | null>(total).fill(null);
  for (const r of ranges || []) for (let i = Math.max(r.first - 1, 0); i < r.last && i < total; i++) owner[i] = r.device;
  const runs: { device: string | null; first: number; last: number }[] = [];
  owner.forEach((device, i) => {
    const last = runs[runs.length - 1];
    if (last && last.device === device) last.last = i + 1;
    else runs.push({ device, first: i + 1, last: i + 1 });
  });
  return runs;
}

export interface ReplyNote {
  greedy: boolean;
  seed: number | null;
  interrupted: { kind: "held" | "offline" | "noRoom"; machines: { machine: string; why: string }[]; read?: number | null } | null;
}

// What a finished or interrupted reply carries, for the line under it.
export function replyNote(extra: ReplyExtra | null | undefined): ReplyNote {
  const note: ReplyNote = { greedy: false, seed: typeof extra?.seed === "number" ? extra.seed : null, interrupted: null };
  if (extra?.sampling) note.greedy = extra.sampling.temperature_used === 0 && extra.sampling.temperature_asked !== 0;
  if (extra?.interrupted) {
    const held = extra.interrupted.held || {};
    const room = extra.interrupted.no_room;
    // No device had room for it: the length is what to change (a shorter conversation, or a shorter context).
    if (room) note.interrupted = { kind: "noRoom", machines: [], read: room.read };
    else note.interrupted = Object.keys(held).length ? { kind: "held", machines: Object.entries(held).map(([machine, why]) => ({ machine, why })) } : { kind: "offline", machines: [] };
  }
  return note;
}

export function gib(bytes: number | null | undefined): string | null {
  if (bytes == null) return null;
  const g = bytes / 2 ** 30;
  return g >= 10 ? `${Math.round(g)} GB` : `${g.toFixed(1)} GB`;
}

export function shortName(model: string | null | undefined): string {
  return (model ?? "").replace(/^.*\//, "").replace(/-Instruct$/, "");
}

// Whether the page asks about usage statistics before anything else: never asked, or asked about less than is
// collected now. A host that collects nothing is never asked about.
export function asksUsage(u: { version: number; choice: string; chosen_version: number | null } | null | undefined): boolean {
  if (!u) return false;
  return u.choice === "unasked" || u.chosen_version !== u.version;
}

// The record screen: every badge in a fixed order, earned or not, the ring's share of the way to the next level, and
// the timeline newest first.
export const BADGES: BadgeId[] = ["combined", "three", "mac_nvidia", "big_model", "million"];
export interface RecordView {
  level: number;
  toNext: number | null; // milestones still to reach for the next level; null at the top
  progress: number; // 0..1 of the way from this level to the next; 1 at the top
  badges: { id: BadgeId; at: number | null }[];
  events: RecordEvent[];
}
export function recordView(r: PoolRecord): RecordView {
  const { level, reached, from, next } = r.level;
  const earned = new Map(r.badges.map((b) => [b.id, b.at]));
  return {
    level,
    toNext: next === null ? null : Math.max(0, next - reached),
    progress: next === null || next <= from ? 1 : Math.min(1, Math.max(0, (reached - from) / (next - from))),
    badges: BADGES.map((id) => ({ id, at: earned.get(id) ?? null })),
    // Reversed before the sort, so of two things at the same second the later one written comes first too.
    events: [...r.events].reverse().sort((a, b) => b.at - a.at),
  };
}

// Machines that run another fjotur version than the driver, with theirs (null: too old to say). Nothing when the
// driver itself does not say, since there is then nothing to compare with.
export function otherVersions(pool: Pool | null): { name: string; version: string | null }[] {
  if (!pool?.version) return [];
  return Object.entries(pool.machines ?? {})
    .filter(([, m]) => m.version !== pool.version)
    .map(([name, m]) => ({ name, version: m.version ?? null }))
    .sort((a, b) => a.name.localeCompare(b.name));
}

// Machines on Wi-Fi among those a running model is spread over: a cable would make each token's trip between them
// shorter and steadier. Nothing when the model is on one machine, since nothing then crosses the network.
export function wifiInLine(list: MachineView[], running: ModelView | null): string[] {
  if (!running) return [];
  const on = list.filter((m) => m.units.some((u) => running.devices.includes(u.name)) || running.devices.includes(m.name));
  if (on.length < 2) return [];
  return on.filter((m) => m.network?.kind === "wifi").map((m) => m.name);
}

// A reply's thinking and its answer. A host that keeps them apart sends the thinking as reasoning_content; one that
// does not leaves it in the text between <think> and </think>, and a model whose template opens the tag itself writes
// only the closing one. `answering` is true once the answer has begun (or when there was no thinking at all).
export interface ReplyParts {
  thinking: string | null;
  answer: string;
  answering: boolean;
}

const OPEN = "<think>";
const CLOSE = "</think>";

export function replyParts(reasoning: string, content: string): ReplyParts {
  let thinking: string | null = reasoning ? reasoning : null;
  let answer = content;
  const lead = content.trimStart();
  if (lead.startsWith(OPEN) || (lead.length > 0 && OPEN.startsWith(lead))) {
    const rest = lead.startsWith(OPEN) ? lead.slice(OPEN.length) : "";
    const end = rest.indexOf(CLOSE);
    const inside = end >= 0 ? rest.slice(0, end) : rest;
    thinking = (thinking || "") + inside;
    if (end < 0) return { thinking: thinking.trim(), answer: "", answering: false };
    answer = rest.slice(end + CLOSE.length);
  } else {
    const end = content.indexOf(CLOSE);
    if (end >= 0) {
      thinking = (thinking || "") + content.slice(0, end);
      answer = content.slice(end + CLOSE.length);
    }
  }
  answer = answer.trimStart();
  if (thinking === null) return { thinking: null, answer, answering: true };
  return { thinking: thinking.trim(), answer, answering: answer.length > 0 };
}

// A batch as the screens tell it: what is done, what goes on, what waits, and which machines are out of it.
export interface BatchView {
  id: string;
  title: string;
  done: number;
  running: number;
  waiting: number;
  failed: number;
  unusable: number; // could not be read, or too long for the model
  total: number;
  active: boolean; // still has work to do
  held: string[]; // machines taken back while the others go on
  waitingFor: string[]; // nothing can go on until these come back; "pool" when no layout can be made
  waitReason: { reason: string; what: string | null } | null; // the newer host's way of saying the same
  others: string[]; // machines that finished pieces lately, held ones left out
  etaMinutes: number | null;
}

// A device name is "<machine>.<unit>"; the screens talk about machines.
export function machineOf(device: string): string {
  return device.split(".")[0];
}

function isReason(w: Batch["waiting_for"]): w is { reason: WaitReason; what?: string | null } {
  return Boolean(w && !Array.isArray(w) && typeof (w as { reason?: unknown }).reason === "string");
}

// Two kinds of batch: asking a model (the older hosts say no kind) and running a command.
export function isCommand(b: Batch): boolean {
  return b.kind === "command";
}

// The asking batch's plan is an id to read; the command batch carries its plan.
export function planId(b: Batch): string | null {
  return typeof b.plan === "string" ? b.plan : null;
}
export function commandPlan(b: Batch): CommandPlan | null {
  return b.plan && typeof b.plan === "object" ? b.plan : null;
}

// A command as people read it: its words, with {each} and {out:…} left as they are.
export function commandText(p: CommandPlan | null): string {
  return (p?.command ?? []).join(" ");
}

function batchTitle(b: Batch): string {
  if (isCommand(b)) return commandText(commandPlan(b)) || b.id;
  return (b.instruction ?? "").split("\n")[0].trim() || b.id;
}

export function batchView(b: Batch): BatchView {
  const c = b.counts;
  const held = Object.keys(b.held ?? {});
  const firstLine = batchTitle(b);
  return {
    id: b.id,
    title: firstLine.length > 28 ? `${firstLine.slice(0, 28)}…` : firstLine,
    done: c.done, running: c.running, waiting: c.waiting, failed: c.failed, unusable: (c.unreadable ?? 0) + (c.too_long ?? 0), total: c.total,
    active: ["scheduled", "running", "waiting_for"].includes(b.state),
    held,
    waitingFor: b.state === "waiting_for" && !isReason(b.waiting_for)
      ? (Array.isArray(b.waiting_for) ? b.waiting_for.map((w) => (typeof w === "string" ? w : String((w as { machine?: string })?.machine ?? ""))).filter(Boolean) : Object.keys(b.waiting_for ?? {}))
      : [],
    waitReason: b.state === "waiting_for" && isReason(b.waiting_for) ? { reason: b.waiting_for.reason, what: b.waiting_for.what ?? null } : null,
    others: [...new Set((b.machines ?? []).map(machineOf))].filter((m) => !held.includes(m)),
    etaMinutes: b.state === "running" && b.eta_s != null ? Math.max(1, Math.round(b.eta_s / 60)) : null,
  };
}

// For each field, how many done pieces left it empty: a contract without an end date is common, not a failure.
export function emptyFields(shape: BatchShape | undefined, pieces: BatchPiece[]): [string, number][] {
  if (shape?.kind !== "fields") return [];
  const done = pieces.filter((p) => p.state === "done" && p.value && typeof p.value === "object");
  return shape.names.map((name): [string, number] => [name, done.filter((p) => (p.value as Record<string, string | null>)[name] == null || (p.value as Record<string, string | null>)[name] === "").length]).filter(([, n]) => n > 0);
}

// The next time the clock says this hour (local), as seconds since 1970: "tonight at 11", or tomorrow's if it has passed.
export function nextAt(nowSeconds: number, hour: number): number {
  const d = new Date(nowSeconds * 1000);
  d.setHours(hour, 0, 0, 0);
  if (d.getTime() / 1000 <= nowSeconds) d.setDate(d.getDate() + 1);
  return Math.floor(d.getTime() / 1000);
}

// A size people read: MB below a gigabyte, GB from there.
export function size(bytes: number): string {
  if (bytes >= 2 ** 30) return gib(bytes) as string;
  if (bytes >= 2 ** 20) return `${Math.round(bytes / 2 ** 20)} MB`;
  return bytes >= 1024 ? `${Math.round(bytes / 1024)} KB` : `${bytes} B`;
}

// Why a piece was not done, in the page's words: the host sends a code for it (the English reason is for logs).
const WHY: Record<string, string> = {
  no_field: "batch.why.noField", not_json: "batch.why.shape", not_object: "batch.why.shape", wrong_fields: "batch.why.shape",
  not_one_value: "batch.why.shape", empty: "batch.why.empty", cut_off: "batch.why.cutOff", thought_out: "batch.why.thoughtOut", refused: "batch.why.refused",
  unreadable: "batch.why.noText", too_long: "batch.why.tooLong", pool_error: "batch.why.pool", bad_request: "batch.why.request",
  exit: "batch.why.exit", environment: "batch.why.environment", runner: "batch.why.runner", timeout: "batch.why.timeout",
  memory: "batch.why.memory", output_too_large: "batch.why.outputTooLarge", input_mismatch: "batch.why.inputChanged", cannot_meet: "batch.why.cannotMeet",
};
export function reasonKey(code: string | null | undefined): string | null {
  return code ? (WHY[code] ?? null) : null;
}

// Making a pool from the page (docs/web-api.md, "還沒有池子時"). How much this machine would lend if it kept `keepFree`
// for its owner instead of what it keeps now: the processor's share is the host's figure for now, moved by the
// difference and capped by the most it may lend; the graphics cards lend on top of it, whatever the owner keeps. An
// estimate until the host applies it; empty keeps the host's default.
export function setupLendable(memory: Setup["memory"], keepFree: number | null): number {
  const keptNow = memory.keep_free_gib ?? memory.keep_free_default_gib;
  const kept = keepFree ?? memory.keep_free_default_gib;
  let processor = memory.lendable_now_gib + keptNow - kept;
  if (memory.lend_at_most_gib !== null) processor = Math.min(processor, memory.lend_at_most_gib);
  return Math.round((Math.max(0, processor) + (memory.cards_gib ?? 0)) * 10) / 10;
}

// While a pool is being made the host restarts as its driver and cannot be reached for a few seconds; only this long
// without an answer is a failure.
export const SETUP_UNREACHABLE_S = 30;
export function setupLost(creating: boolean, lastAnswerAt: number, now: number): boolean {
  return creating && now - lastAnswerAt > SETUP_UNREACHABLE_S;
}

// A download's pace, from what was read of it over the last PACE_WINDOW_S seconds: how many bytes a second, and how
// long the rest takes at that pace. Nothing until two readings are far enough apart to say, or while it stands still.
export interface PaceReading { at: number; done: number }
export const PACE_WINDOW_S = 20;
const PACE_MIN_SPAN_S = 2;

export function downloadPace(readings: PaceReading[], total: number): { perSecond: number; leftS: number } | null {
  if (readings.length < 2) return null;
  const last = readings[readings.length - 1];
  const first = readings.find((r) => r.at >= last.at - PACE_WINDOW_S) ?? readings[0];
  const span = last.at - first.at;
  if (span < PACE_MIN_SPAN_S || last.done <= first.done) return null;
  const perSecond = (last.done - first.done) / span;
  return { perSecond, leftS: Math.max(0, (total - last.done) / perSecond) };
}

// Bytes a second as people read them on a download: MB/s, or GB/s once it is that fast.
export function rate(perSecond: number): string {
  return perSecond >= 1e9 ? `${(perSecond / 1e9).toFixed(1)} GB/s` : `${Math.max(1, Math.round(perSecond / 1e6))} MB/s`;
}

// 8192 → "8K", 131072 → "128K".
export function contextLabel(tokens: number): string {
  return tokens % 1024 === 0 ? `${tokens / 1024}K` : String(tokens);
}

// How a model sits in what the pool lends: green while it takes at most half, yellow above half, orange above 80%,
// red from 95%, which fills it, or where it does not fit; "none" where the pool lends an amount not known.
export type FitTone = "green" | "yellow" | "orange" | "red" | "none";

export interface MemoryFit {
  bytes: number | null; // what it needs
  atLeast: boolean; // the weights alone: what its context takes on top is not known here
  share: number | null; // of what the pool lends, 1 = all of it
  tone: FitTone;
}

// How much of what is lent a model's weights may take: the host's own measure when it is asked to run one
// (host/no_pool.py, HEADROOM).
const FILLS = 0.9;

// What a model needs and how that sits in what the pool lends. A served model takes what its layout counts on, its
// context included. Where the pool's layout says a model does not fit, the need is what the pool lends now and the
// least that would make it fit, which counts its context too. Elsewhere only its weights are known, so the figure is
// a floor. What the layout says does not fit is red whatever the share.
export function memoryFit(m: Pick<ModelView, "size" | "fits" | "shortfall" | "placedBytes">, lentBytes: number | null): MemoryFit {
  const short = m.fits === false && m.shortfall != null && lentBytes != null;
  const bytes = m.placedBytes != null ? m.placedBytes : short ? Math.max(m.size ?? 0, lentBytes + m.shortfall!) : m.size;
  const share = bytes != null && lentBytes ? bytes / lentBytes : null;
  const atLeast = m.placedBytes == null && !short;
  // Where only the weights are known, the host turns a model down that they alone would fill the pool with.
  const refused = atLeast && share != null && share > FILLS;
  return { bytes, atLeast, share, tone: refused ? "red" : fitTone(share, lentBytes, m.fits) };
}

export function fitTone(share: number | null, lentBytes: number | null, fits: boolean | null): FitTone {
  if (fits === false) return "red";
  if (lentBytes == null) return "none";
  if (share == null) return lentBytes <= 0 ? "red" : "none"; // a pool that lends nothing has room for nothing
  // By the whole percent the page shows, so the number and the colour never disagree.
  const pct = Math.round(share * 100);
  if (pct <= 50) return "green";
  if (pct <= 80) return "yellow";
  return pct < 95 ? "orange" : "red";
}

// A model's family, from its name: the name and version it is one size of (Qwen/Qwen3.5-4B → Qwen3.5,
// ornith-ai/Ornith-1.5-35B-A3B → Ornith-1.5, a name with no version → its first word).
export function familyOf(name: string): string {
  const parts = shortName(name).split(/[-_ ]/).filter(Boolean);
  if (!parts.length) return name;
  if (/\d/.test(parts[0]) || parts.length < 2) return parts[0];
  return /^v?\d+(\.\d+)*$/i.test(parts[1]) ? `${parts[0]}-${parts[1]}` : parts[0];
}

// The family's name and version apart, for ordering: Qwen3.8 → ["qwen", [3, 8]].
function familyKey(family: string): [string, number[]] {
  const at = family.search(/[-_ ]?v?\d/i);
  const word = (at < 0 ? family : family.slice(0, at)).toLowerCase();
  const version = at < 0 ? [] : (family.slice(at).match(/\d+/g) || []).map(Number);
  return [word, version];
}

function newerFirst(a: number[], b: number[]): number {
  for (let i = 0; i < Math.max(a.length, b.length); i++) if ((a[i] ?? 0) !== (b[i] ?? 0)) return (b[i] ?? 0) - (a[i] ?? 0);
  return 0;
}

// The arrangement someone made of the Models screen, as kept: groups in order, each with its models in order. A group
// made from a family keeps the id "family:<family>" and a null name while it is not renamed.
export interface Arrangement {
  v: 1;
  groups: { id: string; name: string | null; models: string[] }[];
}

export interface ModelGroup<M> {
  id: string;
  label: string;
  family: string | null; // the family it was made from; null for one someone made
  models: M[];
}

const FAMILY = "family:";

// The models in groups: as someone arranged them, and every model they did not place in its family's group, which is
// made where there is none. Without an arrangement each family is a group: the name with the most models first, its
// newer versions before older ones, and in each group the smaller models first. A family's group left empty goes; a
// group someone made stays, empty or not, until it is removed. A model no longer in the catalog is left out.
export function arrange<M extends { name: string; size: number | null }>(list: M[], saved: Arrangement | null): ModelGroup<M>[] {
  const byName = new Map(list.map((m) => [m.name, m]));
  const placed = new Set<string>();
  const groups: ModelGroup<M>[] = [];
  for (const g of saved?.groups || []) {
    if (groups.some((h) => h.id === g.id)) continue;
    const models: M[] = [];
    for (const n of g.models) if (byName.has(n) && !placed.has(n)) placed.add(n), models.push(byName.get(n)!);
    const family = g.id.startsWith(FAMILY) ? g.id.slice(FAMILY.length) : null;
    groups.push({ id: g.id, label: g.name || family || "", family, models });
  }
  const families = new Map<string, M[]>();
  for (const m of list) if (!placed.has(m.name)) families.set(familyOf(m.name), [...(families.get(familyOf(m.name)) || []), m]);
  const perWord = new Map<string, number>();
  for (const m of list) perWord.set(familyKey(familyOf(m.name))[0], (perWord.get(familyKey(familyOf(m.name))[0]) || 0) + 1);
  const order = [...families.keys()].sort((a, b) => {
    const [wa, va] = familyKey(a), [wb, vb] = familyKey(b);
    return (perWord.get(wb)! - perWord.get(wa)!) || wa.localeCompare(wb) || newerFirst(va, vb) || a.localeCompare(b);
  });
  for (const family of order) {
    const models = families.get(family)!.sort((a, b) => (a.size ?? Infinity) - (b.size ?? Infinity) || a.name.localeCompare(b.name));
    const there = groups.find((g) => g.id === FAMILY + family);
    if (there) there.models.push(...models);
    else groups.push({ id: FAMILY + family, label: family, family, models });
  }
  return groups.filter((g) => g.models.length || !g.id.startsWith(FAMILY) || g.label !== g.family);
}

// What is kept of groups as drawn: their order, names and models.
export function arrangement(groups: ModelGroup<{ name: string }>[]): Arrangement {
  return { v: 1, groups: groups.map((g) => ({ id: g.id, name: g.label === g.family ? null : g.label, models: g.models.map((m) => m.name) })) };
}

// A model moved into a group, before the model at `index` there (at the end past the last).
export function moveModel(a: Arrangement, model: string, to: string, index: number): Arrangement {
  const from = a.groups.find((g) => g.models.includes(model));
  const at = from?.id === to ? from.models.indexOf(model) : -1;
  const groups = a.groups.map((g) => ({ ...g, models: g.models.filter((n) => n !== model) }));
  const into = groups.find((g) => g.id === to);
  if (!into) return a;
  const where = at >= 0 && at < index ? index - 1 : index;
  into.models.splice(Math.max(0, Math.min(where, into.models.length)), 0, model);
  return { v: 1, groups };
}

// A group moved to `index` among the groups.
export function moveGroup(a: Arrangement, id: string, index: number): Arrangement {
  const from = a.groups.findIndex((g) => g.id === id);
  if (from < 0) return a;
  const groups = a.groups.filter((g) => g.id !== id);
  groups.splice(Math.max(0, Math.min(index, groups.length)), 0, a.groups[from]);
  return { v: 1, groups };
}

// A group renamed; a family's group given its family's name, or none, is called by its family again.
export function renameGroup(a: Arrangement, id: string, name: string): Arrangement {
  const family = id.startsWith(FAMILY) ? id.slice(FAMILY.length) : null;
  const named = name.trim();
  return { v: 1, groups: a.groups.map((g) => (g.id === id ? { ...g, name: !named || named === family ? (family ? null : g.name) : named } : g)) };
}

// A new empty group, first, so it is in sight to move models into.
export function addGroup(a: Arrangement, id: string, name: string): Arrangement {
  return { v: 1, groups: [{ id, name, models: [] }, ...a.groups] };
}

// A group removed: its models go back to their families' groups.
export function removeGroup(a: Arrangement, id: string): Arrangement {
  return { v: 1, groups: a.groups.filter((g) => g.id !== id) };
}

// An arrangement read back from storage: anything not of this shape is no arrangement, not an error.
export function readArrangement(text: string | null): Arrangement | null {
  try {
    const a = JSON.parse(text || "null");
    const ok = a?.v === 1 && Array.isArray(a.groups) && a.groups.every((g: unknown) => {
      const h = g as Arrangement["groups"][number];
      return typeof h?.id === "string" && (h.name === null || typeof h.name === "string") && Array.isArray(h.models) && h.models.every((n) => typeof n === "string");
    });
    return ok ? a : null;
  } catch {
    return null;
  }
}

// Whether a key belongs to an input method still turning what was typed into words: Enter then takes the words, and does
// not end the field.
export function composing(e: { isComposing?: boolean; keyCode?: number }): boolean {
  return Boolean(e.isComposing) || e.keyCode === 229;
}

// What a model stopped for its owner's memory still lacks, and about when it is tried again (Unix seconds), by the machine's
// own report. Nothing of a report written before `changedAt`, when the owner set another amount: it speaks of the old one.
export function heldForMemory(status: Pick<Status, "at" | "yield"> | null, changedAt = 0): { short: MemoryShort | null; againAt: number | null } {
  const memory = status?.yield?.memory;
  if (!status || !memory || !((status.at ?? 0) > changedAt)) return { short: null, againAt: null };
  const aside = Array.isArray(memory.stepped_aside) ? [] : Object.values(memory.stepped_aside ?? {});
  const after = Math.max(0, ...aside.map((a) => a.back_after_s));
  return { short: memory.short ?? null, againAt: after ? status.at + after : null };
}
