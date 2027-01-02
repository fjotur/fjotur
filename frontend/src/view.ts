// What the pages show, worked out from what the host reports. No I/O and no React here: given this machine's status,
// the driver's pool view (or null on a member), the catalog and the time, it returns plain objects the pages draw.
// Fields the host does not report yet come out null, and the pages leave them out.
import type { Before, MemoryShort, BadgeId, Catalog, LayerRange, PlacedModel, MachineReport, ModelFiles, ModelRoles, Pool, PoolRecord, RecordEvent, ReplyExtra, Status, Unit, JobsNow, HeldFor, Warmth, WarmthState, NetworkLink, NotStarted, Batch, BatchPiece, BatchShape, WaitReason, CommandPlan, Setup, ShortHere, Creating, ServeChange } from "./host";

export const STALE_SECONDS = 45; // a machine that has not reported for longer is shown as last known

// One that has not reported for this long may be gone for good, and can be taken out of the pool from the page: it may as
// well be only turned off, so not before.
const GONE_SECONDS = 24 * 3600;
export function maybeGone(m: Pick<MachineView, "own" | "reportedAt">, now: number): boolean {
  return !m.own && Boolean(m.reportedAt) && now - m.reportedAt! > GONE_SECONDS;
}

// The reports are timed by the clock of the machine that made them, and the page may be open on another, whose clock may
// be hours off: `at` and `ageS` are when one was made and how old it was as it came, `cameAt` when that was by the page's.
// What to add to its times to have them by the page's clock; nothing where a host does not say how old it is.
export function toPageTime(at: number | null | undefined, ageS: number | null | undefined, cameAt: number): number {
  return at && ageS != null && cameAt ? cameAt - (at + ageS) : 0;
}
export function statusInPageTime(status: Status | null, cameAt: number): Status | null {
  return status && { ...status, at: status.at + toPageTime(status.at, status.age_s, cameAt) };
}
export function poolInPageTime(pool: Pool | null, cameAt: number): Pool | null {
  const add = toPageTime(pool?.said_at, pool?.age_s, cameAt);
  if (!pool?.machines || !add) return pool;
  return { ...pool, machines: Object.fromEntries(Object.entries(pool.machines).map(([name, m]) => [name, m.reported_at ? { ...m, reported_at: m.reported_at + add } : m])) };
}

export type MachineStateName = "offline" | "paused" | "yielded" | "stalled" | "computing" | "jobs" | "downloading" | "loaded" | "idle";

export interface ModelOnMachine {
  state: string;
  pct: number | null;
  error: string | null;
  noRoom: boolean;
  disconnected: boolean; // kept on a disk that is not connected: it comes back by itself once the disk does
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
  stopped: Stopped | null; // held for memory: its models are stopped until enough is free
  supplier: boolean; // lent in by someone else: runs nothing that holds what is asked, so its units wait
  units: UnitView[];
  models: Record<string, ModelOnMachine>;
  files: Record<string, ModelFiles> | null; // null: an older version, which cannot delete them; what deleting each model's files would free here, and how the last deleting went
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
  fileBytes: number | null; // what a machine downloads of it
  ready: string[];
  downloading: (ModelOnMachine & { machine: string }) | null;
  failed: (ModelOnMachine & { machine: string }) | null;
  downloadedBytes: number; // of a download under way: what every machine has of it so far
  wanted: boolean; // its owner had it downloaded without running it: tried again by itself where that failed, until it is called off
  different: boolean; // this machine's app has other files for it than the pool's: it must be updated first
  running: boolean;
  served: boolean; // the pool is set to it, laid out or not
  retired: string | null; // no longer offered: the model that takes its place
  slowWithoutCard: boolean; // writes slowly where no NVIDIA card holds all of it
  onlyServed: boolean; // what the pool serves and nothing else, laid out or not: there is nothing to switch to it
  whyNot: string | null;
  // What would make it fit: the machine that has the least to add, or else one more machine, rounded up to half a GB.
  short: { machine: string; bytes: number } | { machine: null; bytes: number } | null;
  lacksFreeGib: number | null; // not run: how much more would have to be free here to run it; null for none, or not said
  devices: string[];
  layerRanges: LayerRange[] | null;
  warmth: WarmthView | null;
  thinking: "optional" | "always" | null;
  measuring: { etaS: number | null } | null;
  // The pool is being switched to this model, or could not be and serves the one before again.
  switching: { state: "loading"; from: string; waits: Stopped | null } | { state: "went_back"; to: string; reason: WentBackReason | null } | null;
  context: number | null;
  kept: number | null; // answered conversations kept now
  // The lengths that may be chosen, shortest first: how many requests each serves at once and how many answered
  // conversations it keeps, or what it is short of.
  seats: number | null; // how many requests at once
  seatsAsked: number | null; // as its owner chose; null: as the pool finds best
  seatChoices: SeatChoice[]; // none where the host takes no choice
  less: Less | null; // served at a shorter length than its owner chose, or to fewer at once
  rereads: Rereads | null; // no conversation is kept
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
  if (!entries.length) return { state: "unknown", pct: null, error: null, noRoom: false, disconnected: false, missingBytes: null };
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
    disconnected: worst.state === "failed" && Boolean(worst.disconnected),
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
  // A processor is said to be one: by its model alone it could be taken for a graphics card of the same maker.
  const base = list.map((u) => u.commands ? kindName("commands") : u.kind === "cpu" && u.hardware ? `${kindName("cpu")} ${u.hardware}` : u.hardware ?? (u.kind ? kindName(u.kind) : u.name.split(".").pop() ?? u.name));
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

type MachineFound = Omit<MachineView, "state" | "lentBytes" | "runningJobs">;

// Models stopped to leave a machine's owner enough memory: how much more has to be free; where nothing is, what else keeps
// them, since the system may call memory tight with enough of it free; and only where neither does, when they are tried again,
// in Unix seconds. A time beside what is still missing would be a promise nobody can keep. All null where the time is over
// and memory alone is waited for, however long that takes.
export interface Stopped {
  lacksGib: number | null;
  againAt: number | null;
  short: MemoryShort | null;
  // Only of models that have not run yet since Fjotur started: they start by themselves once there is room. What is lacking
  // and what would help, as where a pool is made; null once there is room, or where it is not said.
  notStarted?: Shortage | null;
}

function stoppedOf(found: ({ back_after_s?: unknown; lacks_gib?: unknown } & NotStarted)[], saidAt: number | undefined, short: MemoryShort | null | undefined): Stopped {
  const most = (key: "back_after_s" | "lacks_gib") => Math.max(0, ...found.map((f) => f?.[key]).filter((v): v is number => typeof v === "number" && Number.isFinite(v)));
  const [after, lacks] = [most("back_after_s"), most("lacks_gib")];
  const stopped = { lacksGib: lacks || null, short: lacks ? null : short ?? null, againAt: !lacks && !short && after && saidAt ? saidAt + after : null };
  if (!found.length || !found.every((f) => f?.not_started === true)) return stopped;
  const said = found.find((f) => f.shortage)?.shortage;
  return { ...stopped, notStarted: said ? shortageSaid(said) : null };
}

// What a switch waits for while the new model is out for its owner's memory. Said as the page asks, not as the host wrote
// its status: its time counts from then. Null where it only loads, or where nothing is known of what it waits for.
function waitsFor(change: ServeChange, askedAt: number | undefined): Stopped | null {
  if (!change.waiting) return null;
  const waits = stoppedOf([change.waiting], askedAt, change.waiting.short);
  return waits.lacksGib === null && waits.againAt === null && waits.short === null ? null : waits;
}

function own(status: Status, pool: Pool | null, now: number): MachineFound {
  const report = pool?.machines?.[status.machine];
  // This machine's own report says what each unit is; the pool's copy says it too once the driver has it.
  const aside = status.yield?.memory?.stepped_aside ?? {};
  const heldFor = status.yielding?.held ? status.yielding.for ?? null : null;
  const list = units(status.lent, devicesInUse(pool), (name) => ({ ...report?.units?.[name], ...status.lendable?.[name.slice(status.machine.length + 1)] }));
  return {
    name: status.machine,
    label: labelOf(status.machine, report),
    own: true,
    stale: now - (status.at || 0) > STALE_SECONDS,
    reportedAt: status.at ?? null,
    paused: Boolean(status.paused),
    held: Boolean(status.yielding?.held),
    heldFor,
    stopped: heldFor === "memory" ? stoppedOf(Array.isArray(aside) ? [] : Object.values(aside), status.at, status.yield?.memory?.short) : null,
    supplier: status.role === "supplier",
    units: list,
    models: modelsOn(status.models),
    files: status.model_files ?? null,
    diskFree: status.disk_free_bytes ?? null,
    network: status.network ?? null,
    computing: list.some((u) => u.computing),
    loaded: list.some((u) => u.loaded),
  };
}

function remote(name: string, report: MachineReport, pool: Pool | null, now: number): MachineFound {
  const list = units(report.units, devicesInUse(pool));
  // A machine says apart that its models are stopped for memory: `held` is its owner's use of it.
  const heldFor = report.held ? report.held_for ?? null : report.aside ? "memory" : null;
  return {
    name,
    label: labelOf(name, report),
    own: false,
    stale: now - (report.reported_at || 0) > STALE_SECONDS,
    reportedAt: report.reported_at ?? null,
    paused: Boolean(report.paused),
    held: Boolean(report.held || report.aside),
    heldFor,
    stopped: heldFor === "memory" && report.aside ? stoppedOf([report.aside], report.reported_at, report.aside.short) : null,
    supplier: report.role === "supplier",
    units: list,
    models: modelsOn(report.models),
    files: report.model_files ?? null,
    diskFree: report.disk_free_bytes ?? null,
    network: report.network ?? null,
    computing: list.some((u) => u.computing && u.state === "running"),
    loaded: list.some((u) => u.loaded && u.state === "running"),
  };
}

// The owner's other machines, each with whether its own programs may ask the pool's API: what the driver turns on and off.
// One lent in by someone else never may. One that may and is not among the pool's machines just now can still be turned
// off. Null where this machine does not say.
export interface Asker { name: string; label: string; on: boolean }
export function askers(list: MachineView[], pool: Pool | null): Asker[] | null {
  const on = pool?.api_on;
  if (!on) return null;
  const others = list.filter((m) => !m.own && !m.supplier).map((m) => ({ name: m.name, label: m.label, on: on.includes(m.name) }));
  return [...others, ...on.filter((name) => !list.some((m) => m.name === name)).map((name) => ({ name, label: name, on: true }))];
}

// What this machine can lend, each with how much it lends now (GiB, 0 when none) and the most the page offers. A card
// can lend all of its own. What shares the machine's memory lends what its owner does not keep, up to the most the owner
// lends, as the host has both; where the host has not said how much is kept (it cannot read memory, or has just started),
// all but 8 GiB. Never less than is lent now, or the
// slider would show another amount than that.
export const KEEP_FOR_SYSTEM = 8 * 2 ** 30;
export interface LendRow { unit: string; kind: string; model: string | null; maxGib: number; lentGib: number }
export function lendRows(status: Status | null): LendRow[] {
  if (!status?.lendable) return [];
  const lent = status.lent || {};
  const memory = status.yield?.memory;
  const kept = memory?.keep_free_gib ?? memory?.keep_free_default_gib ?? KEEP_FOR_SYSTEM / 2 ** 30;
  return Object.entries(status.lendable).map(([unit, l]) => {
    const now = lent[unit] ?? lent[`${status.machine}.${unit}`];
    const own = l.memory_total_bytes / 2 ** 30;
    const most = l.kind === "nvidia" ? own : Math.min((memory?.total_gib ?? own) - kept, memory?.lend_at_most_gib ?? Infinity);
    const lentGib = now?.memory_bytes ? Math.round(now.memory_bytes / 2 ** 30) : 0;
    return {
      unit,
      kind: l.kind,
      model: l.model ?? null,
      maxGib: Math.max(0, Math.floor(most), lentGib),
      lentGib,
    };
  });
}

// Machines that lend something but are paused, yielding or gone: why nothing can run, when nothing can. Those whose
// models are stopped for memory are told apart, with what they wait for (`stoppedForMemory`).
export function holding(list: MachineView[]): string[] {
  return list.filter((m) => m.units.length && !isStopped(m) && ["paused", "yielded", "offline"].includes(m.state)).map((m) => m.label);
}

// Those of them that keep a model from running where others wait for memory: none while the waiting ones, with what else is
// lent, hold one of the pool's models by themselves, or where that cannot be told.
export function holdingToo(list: MachineView[], models: Pick<ModelView, "whyNot" | "size">[]): string[] {
  if (!list.some(isStopped)) return holding(list);
  const lent = lendingNow(list), sizes = models.filter((m) => m.whyNot).map((m) => m.size).filter((n) => n !== null);
  return lent !== null && sizes.length && sizes.every((n) => n > lent * FILLS) ? holding(list) : [];
}

// Paused or gone, that is what is said of it: what it said of its memory no longer stands.
function isStopped(m: MachineView): boolean {
  return m.stopped !== null && m.state === "yielded";
}

export function stoppedForMemory(list: MachineView[]): (MachineView & { stopped: Stopped })[] {
  return list.filter((m): m is MachineView & { stopped: Stopped } => isStopped(m));
}

export function machines(status: Status | null, pool: Pool | null, now: number): MachineView[] {
  const list: MachineFound[] = [];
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
// jobs says whether it is running one; a model's unit, whether the layers it holds are being computed. Short of memory, it
// waits: its owner has not held it back.
export function unitState(m: MachineView, u: UnitView): MachineStateName | "waiting" {
  if (isStopped(m)) return u.commands && u.jobs?.running ? "jobs" : "waiting";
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

// How many may use a model at once: what is offered, each with whether it fits (null: not worked out yet) and what it would keep.
export interface SeatChoice { seats: number; fits: boolean | null; kept: number | null; short: ModelView["short"]; why: string | null }
const SEATS = [1, 2, 3, 4];
function seatChoices(placed: PlacedModel | undefined): SeatChoice[] {
  const said = placed?.seat_choices;
  if (!said) return [];
  return SEATS.map((seats) => {
    const c = said[String(seats)];
    return !c ? { seats, fits: null, kept: null, short: null, why: null } : c.fits ? { seats, fits: true, kept: c.kept ?? null, short: null, why: null } : { seats, fits: false, kept: null, short: shortOf(c.missing), why: c.why ?? null };
  });
}

// A model served at a shorter length than its owner chose, or to fewer at once, and what brings it back: hours that begin
// (`backAt`, Unix seconds, with the devices lent only then), fewer conversations kept or more lent (`forKept`), or only room.
export interface Less { length: NowAsked | null; seats: NowAsked | null; forKept: boolean; backAt: number | null; away: { machine: string; unit: string }[] }
interface NowAsked { now: number; asked: number }
const lessThan = (now: number | null | undefined, asked: number | null | undefined): NowAsked | null => (now && asked && now < asked ? { now, asked } : null);
function lessNow(placed: PlacedModel | undefined, pool: Pool | null): Less | null {
  if (!isRunning(placed) || placed?.measuring) return null;
  const length = lessThan(placed?.context, placed?.context_asked), seats = lessThan(placed?.seats, placed?.seats_asked);
  if (!length && !seats) return null;
  const backAt = placed?.context_back_at ?? null;
  const away = backAt === null ? [] : Object.entries(pool?.machines ?? {}).flatMap(([machine, report]) => Object.entries(report.units ?? {})
    .filter(([, u]) => u.state === "held" && (u.does ?? "model") === "model" && u.hours && u.open === false).map(([unit]) => ({ machine, unit })));
  return { length, seats, forKept: placed?.context_for_kept === true, backAt, away };
}

// A model that keeps no conversation reads each from its beginning at every turn. What would have it keep some: the longest
// length below this one that does, and how many requests at once; both null where only more memory would.
export interface Rereads { length: number | null; seats: number | null }
function rereads(placed: PlacedModel | undefined): Rereads | null {
  if (!isRunning(placed) || placed?.measuring || placed?.kept !== 0) return null;
  const lengths = Object.entries(placed.contexts ?? {}).filter(([tokens, c]) => c.fits && (c.kept ?? 0) > 0 && Number(tokens) < (placed.context ?? 0)).map(([tokens]) => Number(tokens));
  return { length: lengths.length ? Math.max(...lengths) : null, seats: placed.kept_if?.seats ?? null };
}

// The catalog's models, with where each is and whether it runs now.
export function models(catalog: Catalog | null, list: MachineView[], pool: Pool | null, change: ServeChange | null = null, wouldLack: Record<string, number> = {}, askedAt?: number, wanted: string[] = []): ModelView[] {
  const own = list.find((mc) => mc.own);
  // A model retired is shown where the pool still serves it, and where its files are here, to be removed.
  const shown = Object.entries(catalog?.models || {}).filter(([name, m]) =>
    !m.retired || pool?.models?.[name] !== undefined || ["ready", "downloading"].includes(own?.models[name]?.state ?? ""));
  return shown.map(([name, m]) => {
    const where = list.map((mc) => ({ machine: mc.name, ...(mc.models[name] || modelState(undefined)) }));
    const placed = pool?.models?.[name];
    return {
      name,
      layers: m.layers,
      size: m.whole?.in_memory ?? m.whole?.size ?? null,
      fileBytes: m.whole?.size ?? null,
      ready: where.filter((w) => w.state === "ready").map((w) => w.machine),
      downloading: where.find((w) => w.state === "downloading") || null,
      failed: where.find((w) => w.state === "failed") || null,
      downloadedBytes: where.reduce((n, w) => n + (w.state === "downloading" ? w.doneBytes ?? 0 : 0), 0),
      wanted: wanted.includes(name),
      different: list.some((mc) => mc.own && mc.models[name]?.state === "different"),
      running: !placed?.measuring && isRunning(placed),
      served: placed !== undefined,
      retired: m.retired?.instead ?? null,
      slowWithoutCard: m.slow_without_card === true,
      onlyServed: placed !== undefined && Object.keys(pool?.models || {}).length === 1,
      whyNot: placed?.measuring ? null : placed?.why_not || null,
      short: placed?.measuring || isRunning(placed) ? null : shortOf(placed?.missing),
      lacksFreeGib: placed?.measuring || isRunning(placed) ? null : wouldLack[name] || null,
      devices: placed?.devices || [],
      layerRanges: placed?.layers || null,
      warmth: warmthView(placed?.warmth, Date.now() / 1000),
      thinking: placed?.thinking ?? null,
      measuring: placed?.measuring ? { etaS: placed.measuring.eta_s ?? null } : null,
      switching: change?.to !== name || change.state === "served" ? null
        : change.state === "loading" ? { state: "loading", from: change.from, waits: waitsFor(change, askedAt) } : { state: "went_back", to: change.from, reason: wentBackReason(change, list) },
      context: placed?.context ?? null,
      kept: placed?.kept ?? null,
      less: lessNow(placed, pool),
      rereads: rereads(placed),
      seats: placed?.seats ?? null,
      seatsAsked: placed?.seats_asked ?? null,
      seatChoices: seatChoices(placed),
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

// What the pool can do now about a retired model it serves: switch to the one that takes its place, or download that
// first. Null where the pool does not serve it, or the other is on its way.
export function retiredStep(m: Pick<ModelView, "retired" | "served">, all: ModelView[]): "switch" | "download" | null {
  const next = m.retired && m.served ? all.find((x) => x.name === m.retired) : undefined;
  if (!next || next.downloading || next.switching?.state === "loading") return null;
  return next.ready.length ? "switch" : "download";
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
  // Lent enough, and too little of it free beside what the machine's owner keeps: lending more would not help.
  if (code === "does_not_fit" && Number(data.needs_gib) <= Number(data.lent_gib)) return { key: "serve.noRoomFree", vars: { model: shortName(model), more: gib(Number(data.short_gib) * 2 ** 30) } };
  if (code === "retired") return { key: "serve.retired", vars: { model: shortName(model), instead: shortName(String(data.instead)) } };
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
  const fits = lent == null ? null : modelList.filter((m) => m.size != null && m.size <= lent * FILLS && !m.lacksFreeGib).sort((a, b) => (b.size || 0) - (a.size || 0))[0] || null;
  // A device is a card, a processor or a machine that lends nothing: the same rows the overview lists under it.
  const devices = list.reduce((n, m) => n + Math.max(1, m.units.length), 0);
  return { devices, online: online.length, lentBytes: lent, largest: fits ? fits.name : null };
}

// The machines a download of this model goes to, the driver first: it, and every other whose units run models and that may
// see what is asked, as the hosts decide it. Not those that have it.
export function downloadsTo(m: Pick<ModelView, "ready">, list: MachineView[], driver: string | null): string[] {
  const to = list.filter((mc) => mc.name === driver || (!mc.supplier && mc.units.some((u) => !u.commands)));
  return [...to.filter((mc) => mc.name === driver), ...to.filter((mc) => mc.name !== driver)].map((mc) => mc.name).filter((name) => !m.ready.includes(name));
}

// Whose files of a model a deleting reaches, with what each frees, and the machines that have it and keep it: those that are
// away, those whose version cannot delete, and those that keep models in a folder of their owner's.
export function filesOf(model: string, list: MachineView[]): { on: { machine: string; bytes: number }[]; away: string[]; older: string[]; ownFolder: string[] } {
  const has = (mc: MachineView) => (mc.files?.[model]?.disk_bytes ?? 0) > 0;
  return {
    on: list.filter((mc) => !mc.stale && has(mc)).map((mc) => ({ machine: mc.name, bytes: mc.files![model].disk_bytes! })),
    away: list.filter((mc) => mc.stale && (has(mc) || mc.models[model]?.state === "ready")).map((mc) => mc.name),
    // (Nothing would be freed where the model is all there: its owner named the folder, and it is left alone.)
    ownFolder: list.filter((mc) => !mc.stale && mc.files !== null && !has(mc) && mc.models[model]?.state === "ready").map((mc) => mc.name),
    older: list.filter((mc) => !mc.stale && mc.files === null && mc.models[model]?.state === "ready").map((mc) => mc.name),
  };
}

// How deleting a model's files went, machine by machine, for as long as it is news. A machine that has not answered well
// after the asking has run out did not do it: it was away, or runs a version that does not know how.
export const REMOVAL_ANSWERS_S = 90, REMOVAL_NEWS_S = 600;
const REMOVAL_WHY = ["in_use", "own_use", "own_folder", "not_ours", "link"]; // those the page has words for
export interface RemovalView { freed: number; going: string[]; not: { machine: string; why: string; words: string }[] }
export function removalOf(model: string, list: MachineView[], now: number): RemovalView | null {
  const out: RemovalView = { freed: 0, going: [], not: [] };
  let any = false;
  for (const mc of list) {
    const gone = mc.files?.[model]?.removal;
    if (!gone || now - gone.at > REMOVAL_NEWS_S) continue;
    any = true;
    if (gone.state === "done") out.freed += gone.freed_bytes ?? 0;
    else if (gone.state === "waiting" && now - gone.at <= REMOVAL_ANSWERS_S) out.going.push(mc.name);
    else out.not.push({ machine: mc.name, why: gone.state === "waiting" || gone.why === "expired" ? "away" : REMOVAL_WHY.includes(gone.why ?? "") ? gone.why! : "error", words: gone.words || gone.why || "?" });
  }
  return any ? out : null;
}

// What the pool lends to a model's layers now: units that are running, on machines that are on, not paused and not
// held by their owner, and any unit still holding layers of a model it serves. A unit closed outside its hours, or on a
// machine its owner is using, still says what it lends once it is back, and is not counted while it holds nothing.
// One stopped for its owner's memory is counted, as the host counts it: a smaller model may run there at once.
// Null where a unit counted does not say its amount.
export function lendingNow(list: MachineView[]): number | null {
  let lent = 0;
  for (const m of list) {
    if (m.state === "offline") continue;
    const lending = isStopped(m) || !["paused", "yielded"].includes(m.state);
    for (const u of m.units) {
      if (u.commands || !(u.loaded || (lending && (u.state === "running" || isStopped(m))))) continue;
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

// How much of a download is there: below 1 GB in MB, or its first tenth would read as nothing. The unit once where both have it.
export function downloadedOf(done: number, total: number): string {
  const said = (bytes: number): [string, string] => (bytes < 2 ** 30 ? [String(Math.floor(bytes / 2 ** 20)), "MB"] : [String(Math.round((bytes / 2 ** 30) * 10) / 10), "GB"]);
  const [a, unit] = said(done), [b, of] = said(total);
  return `${a}${unit === of ? "" : ` ${unit}`} / ${b} ${of}`;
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
// shorter and steadier. Nothing when the model is on one machine, since nothing then crosses the network, nor of a
// machine that has gone quiet.
export function wifiInLine(list: MachineView[], running: ModelView | null): string[] {
  if (!running) return [];
  const on = list.filter((m) => m.state !== "offline" && (m.units.some((u) => running.devices.includes(u.name)) || running.devices.includes(m.name)));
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

// Making a pool from the page (docs/web-api.md, "還沒有池子時"). What of this machine's own memory would be left to lend if
// it kept `keepFree` for its owner instead of what it keeps now: the host's figure for now, moved by the difference.
// Below nothing is how much is missing; the host says 0 there, so it is counted from what is free. Empty keeps the
// host's default. Null where the host cannot read its memory, or has not counted yet what this machine can lend: until then
// its other amounts are guesses, which would change by themselves (`setupCounted`).
type SetupHere = Pick<Setup, "memory" | "machine">;
export const setupCounted = ({ memory }: Pick<Setup, "memory">) => memory.cards_gib !== null;
function setupRoom({ memory, machine }: SetupHere, keepFree: number | null): number | null {
  const keptNow = memory.keep_free_gib ?? memory.keep_free_default_gib;
  const kept = keepFree ?? memory.keep_free_default_gib;
  if (!setupCounted({ memory }) || memory.lendable_now_gib === null || keptNow === null || kept === null) return null;
  const now = memory.lendable_now_gib || Math.min(0, (machine.available_gib ?? keptNow) - keptNow);
  return Math.min(now + keptNow - kept, memory.lend_at_most_gib ?? Infinity);
}

// How much it would lend then: that, and on top of it what the graphics cards lend, whatever the owner keeps. An
// estimate until the host applies it.
export function setupLendable(here: SetupHere, keepFree: number | null): number | null {
  const room = setupRoom(here, keepFree);
  return room === null ? null : Math.round((Math.max(0, room) + (here.memory.cards_gib ?? 0)) * 10) / 10;
}

// Whether a model fits a machine with no pool yet: the host's own word where what the owner keeps is as the host has it,
// else its need against the estimate above. An amount the host names as low enough is, and so is any lower one; one at
// which it does not fit is not, nor is any higher one. Null where the host cannot tell what it needs, or not yet what there
// is, and where the two are so close that only the host can: it gives the need rounded up and what it lends rounded down.
const ROUNDED_AWAY_GIB = 0.2;
type SetupNeeds = Pick<Setup["models"][number], "needs_gib" | "fits_here" | "shortage" | "starts_gib">;
export function setupFits(m: SetupNeeds, here: SetupHere, keepFree: number | null): boolean | null {
  if (m.needs_gib == null || !setupCounted(here)) return null;
  if (keepFree === here.memory.keep_free_gib) return m.fits_here;
  const most = keepAtMost(m, here.memory);
  if (keepFree !== null && most !== null && keepFree <= most) return true;
  const room = setupRoom(here, keepFree), keptNow = here.memory.keep_free_gib ?? here.memory.keep_free_default_gib;
  if (room === null || keptNow === null) return null;
  if (!m.fits_here && (keepFree ?? here.memory.keep_free_default_gib)! >= keptNow) return false;
  const lacks = m.shortage ? lacksThen(m.shortage, here, keepFree) : m.needs_gib - Math.max(0, room) - (here.memory.cards_gib ?? 0);
  return lacks < 1e-6 ? true : lacks < ROUNDED_AWAY_GIB - 1e-6 ? null : false;
}

function keepAtMost(m: SetupNeeds, memory: Setup["memory"]): number | null {
  if (m.fits_here) return memory.keep_free_gib ?? memory.keep_free_default_gib;
  return m.shortage?.keep_free_gib ?? null;
}

// What the host says is missing, which counts more than the model's own need, moved by what was typed since.
function lacksThen(said: ShortHere, { memory }: SetupHere, keepFree: number | null): number {
  const usual = memory.keep_free_default_gib ?? 0;
  return said.lacks_gib + (keepFree ?? usual) - (memory.keep_free_gib ?? usual);
}

// For a model that does not fit now, but would on this machine: how much memory it lacks, and the ways to have it.
// `keep`: what its owner could keep instead, with what the field is then to hold (nothing for the default, or the host
// would take it for their own amount). `close`: with other programs closed it may fit. The host says what would help; only
// for a model that fits as the host has it, and no more with the amount typed, is it worked out here. Null for one that fits, and for one that needs another machine.
export interface SetupShort { lacksGib: number; keep: { gib: number; typed: number | null } | null; close: boolean }
export function setupShort(m: SetupNeeds, here: SetupHere, keepFree: number | null): SetupShort | null {
  const { memory, machine } = here;
  const room = setupRoom(here, keepFree), kept = keepFree ?? memory.keep_free_default_gib;
  if (m.needs_gib == null || room === null || kept === null || setupFits(m, here, keepFree) !== false) return null;
  if (!m.fits_here && !m.shortage) return null;
  const cards = memory.cards_gib ?? 0, most = keepAtMost(m, memory);
  const close = m.shortage ? m.shortage.closing_helps !== false : machine.memory_total_gib !== null && m.needs_gib <= machine.memory_total_gib - kept + cards;
  if (most === null && !close) return null;
  const lacks = m.shortage ? lacksThen(m.shortage, here, keepFree) : m.needs_gib - room - cards;
  return { lacksGib: Math.max(1, Math.round(lacks * 10)) / 10, keep: most === null ? null : { gib: most, typed: m.fits_here ? memory.keep_free_gib : most }, close };
}

// What is asked before a pool is made that this machine is short of memory for: how much is free and how much is missing,
// and the ways to go on that there are. `keep.effect`: what keeping that little may lead to; null at the host's own default
// and above. The host's word on its own figures; for another amount typed, worked out here as above.
// `starts`: there is enough to start the model, not to go on: made all the same, it may stop now and then.
export interface Shortage { freeGib: number | null; lacksGib: number; keep: { gib: number; typed: number | null; effect: "slow" | "stops" | null } | null; close: boolean; unfit: boolean; starts?: boolean }
export function setupShortage(m: SetupNeeds, here: SetupHere, keepFree: number | null): Shortage | null {
  const said = m.shortage ?? null, freeGib = said?.available_gib ?? here.machine.available_gib;
  if (said?.unfit) return shortageSaid(said);
  const short = setupShort(m, here, keepFree);
  if (!short) return null;
  const usual = here.memory.keep_free_default_gib ?? 0;
  const keep = short.keep && { ...short.keep, effect: short.keep.gib < usual ? said?.effect ?? "slow" : null };
  const room = setupRoom(here, keepFree), starts = m.starts_gib != null && room !== null && m.starts_gib <= room + (here.memory.cards_gib ?? 0) + 1e-6;
  return { freeGib, lacksGib: short.lacksGib, keep, close: short.close, unfit: false, ...(starts ? { starts } : {}) };
}

// The same as the host says it in turning a pool away.
export function shortageSaid(said: ShortHere, starts = false): Shortage {
  const keep = said.unfit || said.keep_free_gib === null ? null : { gib: said.keep_free_gib, typed: said.keep_free_gib, effect: said.effect };
  return { freeGib: said.available_gib, lacksGib: said.lacks_gib, keep, close: !said.unfit && said.closing_helps !== false, unfit: said.unfit, ...(starts ? { starts } : {}) };
}

// What is missing now, for a pool the host may have turned away (`refused`). What it says since goes before that: it holds
// only where its figures are too close to tell, and until as much more is free as was missing then.
export function shortageNow(m: SetupNeeds, here: SetupHere, keepFree: number | null, refused: Shortage | null): Shortage | null {
  const now = setupShortage(m, here, keepFree);
  // Turned away for what it takes to go on alone, and no less free since: by the page's rounded figures it might not even start.
  if (now && refused?.starts && now.lacksGib <= refused.lacksGib) return { ...now, starts: true };
  if (now || !refused || setupFits(m, here, keepFree) !== null) return now;
  return (here.machine.available_gib ?? 0) < (refused.freeGib ?? 0) + refused.lacksGib ? refused : null;
}

// How the screen that makes a pool is laid out, decided once from what the host says when it opens: nothing may move under
// the pointer while someone chooses, and what is free changes all the time. The families as on the Models screen, but the
// one with the model the host would take first, then those with one this computer could hold with all its memory. Where
// nothing fits, what to do about it stands before the models. Null until the host knows what the models need and what there is.
export interface SetupLayout { families: string[]; memoryFirst: boolean }
export function setupLayout(here: SetupHere & Pick<Setup, "models">): SetupLayout | null {
  if (!setupCounted(here) || !here.models.some((m) => m.needs_gib != null)) return null;
  const all = here.machine.memory_total_gib;
  const rank = (g: ModelGroup<Setup["models"][number]>) => g.models.some((m) => m.default) ? 0
    : g.models.some((m) => m.needs_gib == null || all === null || m.needs_gib <= all + (here.memory.cards_gib ?? 0)) ? 1 : 2;
  return {
    families: families(here.models).sort((a, b) => rank(a) - rank(b)).map((g) => g.id),
    memoryFirst: here.models.every((m) => setupFits(m, here, here.memory.keep_free_gib) === false),
  };
}

const families = (models: Setup["models"]) => arrange(models.map((m) => ({ ...m, size: m.needs_gib ?? m.size_gib })), null);

// The families in the order decided; one that came since, last.
export function setupGroups(models: Setup["models"], layout: SetupLayout | null): ModelGroup<Setup["models"][number]>[] {
  const at = (id: string) => { const i = layout?.families.indexOf(id) ?? 0; return i < 0 ? Infinity : i; };
  return families(models).map((g, i) => ({ g, i })).sort((a, b) => (at(a.g.id) === at(b.g.id) ? a.i - b.i : at(a.g.id) - at(b.g.id))).map(({ g }) => g);
}

// A model tried with a coding tool and found not to write code: said beside how to connect one, with the model that is
// recommended for it where the catalog names one. Null for any other, tried or not.
export function notForCoding(catalog: Catalog | null, model: string): { use: string | null } | null {
  if (catalog?.models[model]?.coding !== "no") return null;
  return { use: Object.keys(catalog.models).find((name) => catalog.models[name].coding === "recommended") ?? null };
}

// The model said to be recommended: the one the host would serve, unless that is the smallest there is, which is what is
// left where little can be lent and answers too poorly to be recommended.
export function setupRecommended(models: Pick<Setup["models"][number], "name" | "size_gib" | "default">[]): string | null {
  const chosen = models.find((m) => m.default);
  return chosen && models.some((m) => m.size_gib < chosen.size_gib) ? chosen.name : null;
}

// Where the making of a pool stands, as drawn. With the files there, the host says it is starting again for a moment,
// until its devices have come: `reached`, the step already come to, stays then. For longer than that, or with something
// gone wrong, it is as the host says.
export const SETUP_STEPS: Creating["step"][] = ["starting", "downloading", "measuring"];
const BACK_FOR_S = 10;
export function setupStep(making: Creating | null, reached: number): number {
  const said = making ? SETUP_STEPS.indexOf(making.step) : 0;
  return said < reached && making && !making.error && making.step_for_s != null && making.step_for_s < BACK_FOR_S ? reached : said;
}

// While a pool is being made the host restarts as its driver and cannot be reached for a few seconds; only this long
// without an answer is a failure.
export const SETUP_UNREACHABLE_S = 30;
export function setupLost(creating: boolean, lastAnswerAt: number, now: number): boolean {
  return creating && now - lastAnswerAt > SETUP_UNREACHABLE_S;
}

// A download's pace, from what was read of it over the last PACE_WINDOW_S seconds: how many bytes a second, and how
// long the rest takes at that pace. Nothing until two readings are far enough apart to say, or once it stands still.
export interface PaceReading { at: number; done: number }
export const PACE_WINDOW_S = 20;
const PACE_MIN_SPAN_S = 2;
const PACE_STILL_S = 10;

export function downloadPace(readings: PaceReading[], total: number, now: number): { perSecond: number; leftS: number } | null {
  if (readings.length < 2) return null;
  const last = readings[readings.length - 1];
  if (now - last.at > PACE_STILL_S) return null;
  const first = readings.find((r) => r.at >= last.at - PACE_WINDOW_S) ?? readings[0];
  const span = last.at - first.at;
  if (span < PACE_MIN_SPAN_S || last.done <= first.done) return null;
  const perSecond = (last.done - first.done) / span;
  return { perSecond, leftS: Math.max(0, (total - last.done) / perSecond) };
}

// What is happening to a message sent, from when it goes out until its answer is over. "sent" is all that is known while
// the pool has said nothing of it (`Before`).
export type ChatStage = "sent" | "loading" | "queued" | "reading" | "thinking" | "writing";

export function chatStage(before: Before | null, reply: { reasoning?: string; content: string } | null, warmth: WarmthView | null): ChatStage {
  const parts = replyParts(reply?.reasoning || "", reply?.content || "");
  if (parts.answer) return "writing";
  if (parts.thinking !== null) return "thinking";
  if (before) return before.kind;
  // The pool may still say cold for a moment after the message went out; by then it is already loading.
  return warmth && (warmth.state === "cold" || warmth.state === "warming") ? "loading" : "sent";
}

// Seconds until a prompt is read to its end, from how far it was at each of `readings` (in seconds, as they came), or
// null where that cannot be relied on: with fewer than three, over too short a time, while the pace changes (others'
// requests came or went), or once the next is so late that the pace no longer holds.
const LEFT_READINGS = 5;
const LEFT_MIN_SPAN_S = 3;
const LEFT_PACES_APART = 0.25;

export function leftToRead(readings: PaceReading[], total: number, now: number): number | null {
  const seen = readings.slice(-LEFT_READINGS);
  if (seen.length < 3) return null;
  const first = seen[0], middle = seen[Math.floor(seen.length / 2)], last = seen[seen.length - 1];
  const span = last.at - first.at;
  if (span < LEFT_MIN_SPAN_S || last.done <= first.done) return null;
  const pace = (a: PaceReading, b: PaceReading) => (b.at > a.at ? (b.done - a.done) / (b.at - a.at) : Infinity);
  const [early, late] = [pace(first, middle), pace(middle, last)];
  if (Math.abs(early - late) > LEFT_PACES_APART * Math.max(early, late)) return null;
  const since = now - last.at;
  if (since > (2 * span) / (seen.length - 1)) return null;
  const left = (total - last.done) / pace(first, last) - since;
  return left > 0 ? left : null;
}

// Seconds as a clock shows them: 0:07, 2:05, 1:02:05.
export function clockText(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const two = (n: number) => String(n).padStart(2, "0");
  const h = Math.floor(s / 3600);
  return h ? `${h}:${two(Math.floor(s / 60) % 60)}:${two(s % 60)}` : `${Math.floor(s / 60)}:${two(s % 60)}`;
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
export function memoryFit(m: Pick<ModelView, "size" | "fits" | "shortfall" | "placedBytes"> & Partial<Pick<ModelView, "lacksFreeGib">>, lentBytes: number | null): MemoryFit {
  const short = m.fits === false && m.shortfall != null && lentBytes != null;
  const bytes = m.placedBytes != null ? m.placedBytes : short ? Math.max(m.size ?? 0, lentBytes + m.shortfall!) : m.size;
  const share = bytes != null && lentBytes ? bytes / lentBytes : null;
  const atLeast = m.placedBytes == null && !short;
  // Where only the weights are known, the host turns a model down that they alone would fill the pool with.
  // One that its host would stop for the owner's memory is turned down too, however much is lent.
  const refused = Boolean(m.lacksFreeGib) || (atLeast && share != null && share > FILLS);
  return { bytes, atLeast, share, tone: refused ? "red" : fitTone(share, lentBytes, m.fits) };
}

// Whether running a model is asked about first, as one its host may stop for the owner's memory. One whose weights alone
// are too much for what is lent is refused whatever the answer, so there is nothing to ask.
export function mayStop(m: Pick<ModelView, "size" | "lacksFreeGib">, lentBytes: number | null): boolean {
  return Boolean(m.lacksFreeGib) && !(m.size != null && lentBytes != null && m.size > lentBytes * FILLS);
}

// How much more would have to be free here to run a model, where that is what keeps it from running. The host counts it
// for what is lent now, whatever the model's size: for one too large for that, freeing so much would not run it.
export function lacksToRun(m: Pick<ModelView, "size" | "lacksFreeGib">, lentBytes: number | null): number | null {
  return mayStop(m, lentBytes) ? m.lacksFreeGib : null;
}

// From when a model that does not fit now may, by what the machines' hours lend together later in the day: seconds since
// the epoch. Null where it fits now, would not then either, or nothing more is lent later; and where it is the owner's
// memory that is short, which no hours of lending free.
export function fitsFrom(m: Pick<ModelView, "lacksFreeGib">, fit: MemoryFit, most: Pool["lent_most"], now: number): number | null {
  if (m.lacksFreeGib || fit.tone !== "red" || fit.bytes == null || !most || most.from == null || most.from <= now) return null;
  return fit.bytes <= most.bytes * FILLS ? most.from : null;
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

// A group dropped before another, or after the last (null).
export function dropGroup(a: Arrangement, id: string, before: string | null): Arrangement {
  if (id === before) return a;
  const rest = a.groups.filter((g) => g.id !== id);
  const at = before === null ? rest.length : rest.findIndex((g) => g.id === before);
  return at < 0 ? a : moveGroup(a, id, at);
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
