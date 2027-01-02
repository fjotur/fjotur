// What the host reports, as the local interface returns it (docs/web-api.md). Only the fields the page reads.

export type RoleState = "ready" | "waiting" | "downloading" | "failed" | "unknown" | "different";

export interface ModelRole {
  state: RoleState;
  done_bytes?: number;
  total_bytes?: number;
  error?: string | null;
  no_room?: boolean;
  disconnected?: boolean; // its file is linked to, on a disk that is not connected: the host looks again by itself
}

// A model's files on one machine: what deleting them would free there, everything beside the model counted, and how the last
// deleting asked for went. `by` is the machine it was asked on.
export interface ModelFiles {
  disk_bytes?: number;
  removal?: FilesRemoval | null;
}
export interface FilesRemoval {
  state: "waiting" | "done" | "failed";
  at: number;
  by: string;
  freed_bytes?: number;
  why?: "in_use" | "own_use" | "own_folder" | "not_ours" | "link" | "expired" | "unknown_model" | "error" | null;
  words?: string | null; // in the host's own words, where no code says it
}

// A graphics card this machine has and Fjotur does not use yet, by its maker (amd, intel); model null where not known.
export interface UnusedCard {
  kind: string;
  model: string | null;
  memory_total_bytes: number | null;
}

export type ModelRoles = Record<string, ModelRole>; // by role: whole, front, weights

export interface Unit {
  state: string;
  waiting_for?: string | null;
  memory_bytes?: number;
  kind?: string; // nvidia, mac, cpu
  model?: string; // as the system names it, e.g. "NVIDIA GeForce RTX 4070 Ti"
  does?: "model" | "commands"; // what it is lent for: a model's layers (unsaid) or command jobs
  hours?: string | null; // lent only in these hours, by that machine's clock
  open?: boolean; // whether it is within them now
  jobs?: JobsNow | null; // a unit lent to command jobs: what it is running now (unsaid by older hosts)
}

// The command jobs on one machine now: running, waiting their turn, and the memory the running ones use.
export interface JobsNow {
  running: number;
  queued?: number;
  memory_bytes?: number | null;
}

export interface YieldRules {
  full_screen: boolean;
  on_battery: boolean;
  input: boolean;
  active_seconds?: number;
  away_minutes?: number;
  keep_free_gib?: number | null; // at least this much stays the owner's; null: the machine's default
  lend_at_most_gib?: number | null; // models and command jobs together; null: no limit
  short_of_memory?: ShortOfMemory;
  memory?: MemoryState | null; // reported, not set; null when the host cannot read memory
}

// Who gives way first when memory runs short: as the model is busy or not, command jobs always, or the model always.
export type ShortOfMemory = "by_busy" | "stop_commands" | "move_model";

export type MemoryShort =
  | { code: "pressure"; level: "warn" | "critical" }
  | { code: "commit"; left_gib: number }
  | { code: "limit"; short_gib: number; limit_gib: number } // under a container's or a service's memory limit
  | { code: "below_keep"; short_gib: number };

export interface MemoryState {
  keep_free_gib: number | null;
  keep_free_default_gib: number | null; // null, as total_gib, until a host that has just started has read its memory
  lend_at_most_gib: number | null;
  short_of_memory: ShortOfMemory;
  total_gib: number | null;
  available_gib: number | null;
  limit_gib: number | null; // Linux: the most a container or a service lets Fjotur have; null where nothing does
  pressure: string | null;
  models_gib: number;
  room_gib: number | null; // what command jobs may still take
  taking_jobs: boolean;
  short: MemoryShort | null; // why memory is short now; null while there is enough
  // Model units stopped for memory: the soonest each is tried again, and how much more has to be free by then (0:
  // enough is). An older host says neither why nor how much, or the names alone.
  stepped_aside: Record<string, { for_s: number; back_after_s: number; why?: MemoryShort | null; lacks_gib?: number | null } & NotStarted> | string[];
  last: { code: string; ago_s: number; units?: string[]; jobs?: string[] } | null;
}

// Units that have not run since the host started, for want of memory: they start once there has been room for up to a minute.
export interface NotStarted {
  not_started?: boolean;
  shortage?: ShortHere | null; // what would make room; null once there is
}

// What a machine tells its pool of its model units stopped for memory (docs/web-api.md, `aside`).
export interface MemoryAside extends NotStarted {
  units?: string[];
  why?: MemoryShort | null; // why they were stopped
  short?: MemoryShort | null; // why memory is short there now; null while there is enough
  back_after_s?: number | null;
  lacks_gib?: number | null;
}

// Why a machine is held, as a code the page translates (the host's sentence is for logs).
export type HeldFor = "pause" | "full_screen" | "on_battery" | "input" | "memory";

export interface Lendable {
  kind: string; // mac, nvidia, cpu, …
  model?: string;
  memory_total_bytes: number;
  threads?: number;
}

// How a machine reaches the others: by cable or Wi-Fi, and the round trip to the driver when measured.
export interface NetworkLink {
  kind: "wired" | "wifi";
  round_trip_ms?: number;
}

// The last switch of the model the pool serves (docs/web-api.md, PUT /api/serve); kept until the next one.
export interface ServeChange {
  to: string;
  from: string;
  state: "loading" | "served" | "went_back"; // went_back: it could not be served, so the one before is served again
  at: number;
  why: string | null; // what the front said, in English
  code?: "no_room" | "cannot" | "timeout" | "starts" | null; // went_back: the kind of reason
  waiting?: MemoryAside | null; // loading, and out for its owner's memory: what it waits for, as of when the page asked
  missing?: PlacedModel["missing"]; // went_back for want of memory: what would have made it fit
}

export interface Status {
  at: number;
  age_s?: number; // how many seconds ago the host wrote it
  machine: string;
  driver?: boolean;
  role?: "owner" | "supplier"; // what this machine may see; the driver decides, this is for showing
  paused?: boolean;
  yielding?: { held: boolean; why?: string; for?: HeldFor | null };
  unused?: UnusedCard[];
  lendable?: Record<string, Lendable>; // by unit name as the settings call it (cpu, card), not machine.unit
  yield?: YieldRules;
  lent?: Record<string, Unit>;
  models?: Record<string, ModelRoles>;
  disk_free_bytes?: number;
  network?: NetworkLink;
  serve_change?: ServeChange | null; // on the driver
  model_files?: Record<string, ModelFiles>; // not from a host that cannot delete them
  files_gone?: { model: string; freed_bytes: number; at: number; by: string }[]; // deleted here from another machine, until this one's owner has seen it
  downloads?: string[]; // on the driver: the models being downloaded without being served, one whose download failed too
  // By model: how many GiB more would have to be free here to serve it, by the rule models are stopped by; 0: there is
  // room. Only on a driver whose own memory is all the pool is lent.
  would_lack_gib?: Record<string, number>;
  pool_network?: "home network" | "tailnet"; // on the driver: how the pool's machines reach it
}

export interface LayerRange {
  device: string;
  first: number; // 1-based, inclusive
  last: number;
}

// Whether a model is loaded (docs/idle.md): idle pools keep nothing in memory and load on the first request.
export type WarmthState = "cold" | "warming" | "warm" | "cooling";
export interface Warmth {
  state: WarmthState;
  since?: number;
  idle_after_s?: number;
  // Bytes loaded, by unit, null where a unit cannot tell; ready once that unit has all of its share, which the front
  // knows even when the sizes are not told.
  devices?: Record<string, { done: number | null; total: number | null; ready?: boolean }>;
  eta_s?: number | null;
  cold_at?: number; // while cooling: when it lets go
}

export interface PlacedModel {
  warmth?: Warmth;
  devices?: string[];
  why_not?: string | null;
  // When it does not fit: how much more each device would have to lend, it alone, for it to fit, and how much one
  // more machine as fast as the slowest would have to lend. Bytes, worked out by the same placing.
  missing?: { lend_more?: Record<string, number>; another_machine?: number | null } | null;
  layers?: LayerRange[];
  working?: boolean; // a request is being answered right now; a host that does not say counts as not working
  // Whether the model writes its thinking before the answer: "optional" when a request may turn it off
  // (chat_template_kwargs.enable_thinking), "always" when it cannot be. A host that does not say: it does not think.
  thinking?: "optional" | "always";
  // The first start of a pool measures its devices before it takes requests; meanwhile nothing else said of the model
  // is current. eta_s only where the host can tell (the same step took that long before).
  measuring?: { since: number; step: "layers" | "together"; eta_s?: number | null } | null;
  // The positions one request may fill now, and for each length the owner may choose whether it fits on the devices
  // here now (docs/web-api.md, PUT /api/context).
  context?: number;
  // The length its owner chose, where less memory lent now makes it shorter; and when it is that long again, where a machine
  // lent only in its hours is what is missing (Unix seconds).
  context_asked?: number;
  context_back_at?: number | null;
  context_for_kept?: boolean; // the length chosen has room, but not beside the conversations its owner chose to keep
  contexts?: Record<string, ContextFit>;
  // Answered conversations kept, so that a next turn does not read again what came before; why not more stays in
  // pool.json (kept_why) for those who look there.
  kept?: number;
  seats?: number; // requests it answers at once
  seats_asked?: number | null; // what its owner chose; null: the pool finds the number itself
  // For each number the owner may choose, whether it fits at the length served now. They are worked out one after another: one
  // that is not there yet is not known.
  seat_choices?: Record<string, ContextFit>;
  // Where none is kept: with how many requests at once some would be; null where fewer would not do either.
  kept_if?: { seats: number; kept: number } | null;
  // The model as laid out, by device: what the layout counts on there (its weights and what every seat remembers at
  // the context served) and what is loaded now, in GiB.
  holds?: Record<string, { loaded_gib?: number; planned_gib?: number; room_gib?: number }>;
}

export type ContextFit =
  | { fits: true; seats?: number; kept?: number; devices?: string[] }
  // file_positions: the model file holds no more positions than this, so no added memory makes the length fit.
  | { fits: false; why?: string; missing?: PlacedModel["missing"]; file_positions?: number };

export interface MachineReport {
  display_name?: string; // the name someone gave it; the key stays the machine's own name
  models?: Record<string, ModelRoles>;
  model_files?: Record<string, ModelFiles>;
  disk_free_bytes?: number;
  paused?: boolean;
  held?: string | null;
  held_for?: HeldFor | null;
  aside?: MemoryAside | null; // model units there stopped for memory; an older host does not say
  units?: Record<string, Unit>;
  reported_at?: number;
  role?: "owner" | "supplier"; // as the driver gave it: a supplier's machine runs nothing that holds what is asked
  network?: NetworkLink;
  version?: string; // the fjotur version that machine runs; an older host does not say
  wire?: number; // the protocol version it and the driver agreed on
  wire_versions?: [number, number]; // the protocol versions it speaks, oldest and newest
}

export interface Pool {
  models?: Record<string, PlacedModel>;
  machines?: Record<string, MachineReport>;
  http_port?: number;
  driver?: string; // the driver's machine name
  via?: string; // on a member: the driver this copy came from
  age_s?: number | null; // how many seconds ago it was written here; on a member, how long ago it came
  said_at?: number; // when the driver's front said it, by the driver's clock, as `reported_at` of its machines is
  stale?: boolean; // on a member: the driver has not answered for a while; this is the last copy
  version?: string; // the driver's own fjotur version
  // On the driver: the machines whose own programs may ask the pool's API. Left out where that is not known, or by an older host.
  api_on?: string[];
  // The most lent to models at once in the day ahead, and when that first begins (null: already) and ends (null: not
  // within the day). Null: nothing is lent. A sum: whether a model fits is still the layout's to say.
  lent_most?: { bytes: number; from: number | null; until: number | null } | null;
  wire_versions?: [number, number];
}

// Why this machine's host has no pool to give: it never reached the driver, its role may not see the pool, it was
// taken out of it (the pool knows its credential no more), or it is an older host that only the driver answers on. `driver` names the driver when the host knows it.
export type PoolGone = "driver_unreachable" | "not_allowed" | "taken_out" | "not_driver";
export interface NoPool {
  noPool: PoolGone;
  driver: string | null;
}

export interface Catalog {
  // `size` is the file, which is what a download takes; `in_memory` what of it a device keeps in memory, where a part
  // is read from the disk as it is needed. Without it, all of the file is.
  // `coding`: whether a coding tool gets work done with it, where that was tried; left out where it was not.
  // `slow_without_card`: it writes slowly where no NVIDIA card holds all of it; left out by older hosts, and where it is not so.
  // `retired`: a pool that serves it goes on, and it is not chosen anew; `instead` is the model that takes its place.
  models: Record<string, { layers: number; whole?: { size: number; in_memory?: number }; coding?: "no" | "recommended"; slow_without_card?: boolean; retired?: { instead: string } }>;
}

export interface Endpoint {
  url: string;
  key: string;
}

export interface ReplyExtra {
  sampling?: { temperature_asked: number; temperature_used: number; why?: string };
  interrupted?: { why?: string; held?: Record<string, string>; no_room?: { positions: number | null; read: number | null } };
  served_by?: { layers: LayerRange[]; helpers?: string[]; by_helper?: boolean; carries?: number; load_ms?: number };
  load_ms?: number; // how long this reply waited for the model to load
  seed?: number; // a sampled reply: the seed it was written with; the same request and seed write the same text
  cutShort?: boolean; // ended because the positions the model is served for ran out (finish_reason "length")
}

// How far the prompt has been read, sent while nothing is written yet (docs/web-api.md "對話的思考與讀提示").
export interface Reading {
  done: number;
  total: number;
}

// What the pool said last of a message sent, before anything is written: it waits for its turn, behind so many where
// that is known, or its prompt is being read, with how far where the devices can say.
export type Before = { kind: "queued"; ahead: number | null } | { kind: "reading"; reading: Reading | null };

// What sharing to the device catalog would send (docs/web-api.md "機器圖鑑的報告"): only these fields, no names.
export interface CatalogReport {
  format: number;
  fjotur: string;
  test: { model: string; revision: string; temperature: number; max_tokens: number; prompt_sha256: string };
  machines: number;
  devices: { device: number; kind: string; model: string | null; memory_gb: number | null; threads?: number; os: string | null; layers: [number, number] | null; helper: boolean }[];
  speed: { read_tokens_per_s: number; write_tokens_per_s: number; input_tokens: number; output_tokens: number };
  answer_sha256: string;
}

// Usage statistics (docs/usage-data.md): asked once, before anything is sent, and asked again when what is collected
// changes. "unasked" sends nothing, as "no" does.
export type UsageChoice = "unasked" | "share" | "no";
export type UsageTopic = "pool" | "use" | "models" | "problems";
export interface UsageReport {
  topic: UsageTopic;
  body: Record<string, unknown>;
}
export interface Usage {
  version: number; // the version of what is collected now
  choice: UsageChoice;
  chosen_version: number | null; // the version the choice was made for
  preview: UsageReport[]; // what this machine would send this week, made by the host
  sent: { at: number; report: UsageReport }[]; // the latest reports sent, newest first
}

// The pool's own record (docs/web-api.md "我的紀錄"): what it has done, kept by the driver, never smaller. The host
// works out the level and the badges; the page only draws them.
export type DeviceKind = "mac" | "nvidia" | "cpu";
export type BadgeId = "combined" | "three" | "mac_nvidia" | "big_model" | "million";
export type RecordEvent =
  | { at: number; code: "installed" }
  | { at: number; code: "machine_joined"; kind: DeviceKind }
  | { at: number; code: "machine_left"; kind: DeviceKind; months?: number } // months: how long it was in the pool, where that is known
  | { at: number; code: "model_first"; model: string; machines: number }
  | { at: number; code: "badge"; badge: BadgeId; model?: string; machines?: number; write_per_s?: number };
export interface PoolRecord {
  since: number;
  level: { level: number; reached: number; from: number; next: number | null };
  kinds: Partial<Record<DeviceKind, number>>;
  badges: { id: BadgeId; at: number }[];
  events: RecordEvent[]; // oldest first
  tokens_written: number;
}

// The pool's card: what stands on it and what its rings are drawn from. Kept on this computer only, and asked for apart
// from the record with the page's token, since it tells which months the computers were used in.
export type RingKind = "mac" | "nvidia" | "amd" | "cpu";
export interface CardComputer {
  id: string; // stands for the computer in `months`; not its name
  kind: RingKind | null; // null: it has worked and has not said yet what it is
  tier_gb: number | null; // memory, rounded down to a common size
  joined: string; // "2025-11"
  left: string | null; // the month it was found gone; it may have done work in it, and comes back as itself
}
export interface PoolCard {
  name: string | null;
  since_month: string; // both months by the driver's clock
  this_month: string;
  computers: CardComputer[]; // as they joined, those that left too
  memory_tier_gb: number | null; // of the computers still in the pool, together
  largest_model: string | null;
  tokens: number; // to two figures
  backup_saved?: string | null; // the month its record was last handed out to be saved from this computer
  level?: PoolRecord["level"]; // as in the record
  milestones?: { id: string; on: string | null }[];
  months: { month: string; work: Record<string, number> }[]; // the months it was used, oldest first: layers times tokens. May be none
}

// What is in a file saved from a pool's record, and what the record here would be with it. Someone else may have made the
// file, so its words are shown as words alone.
export interface RecordLook {
  saved_at: number;
  found: { card: PoolCard; level: PoolRecord["level"] };
  after: { card: PoolCard; level: PoolRecord["level"] };
  adds: boolean; // false: all of it is here already
}

// A batch: many pieces of the same work, one instruction and one model (docs/web-api.md "批次"). Only the driver keeps
// them; a member's host answers 409 not_driver.
export type BatchState = "scheduled" | "running" | "waiting_for" | "done" | "done_with_failures" | "cancelled" | "expired";
// Why nothing goes on: the newer host says it as a reason and what it waits for; the older one named machines.
export type WaitReason = "device" | "capacity" | "consistency" | "approval" | "clock" | "pool" | "destination";
export type BatchShape = { kind: "text" } | { kind: "fields"; names: string[] };
export interface BatchCounts {
  total: number;
  done: number;
  failed: number;
  waiting: number;
  running: number;
  unreadable?: number; // asking batches only
  too_long?: number;
  cancelled?: number; // command batches
}

// A command batch's plan, fixed when it was handed in (docs/web-api.md "指令的批次"): the command with {each} for each
// item's file and {out:name} for its outputs, and what it runs with.
export interface CommandPlan {
  command: string[];
  workdir?: string;
  code_sha256?: string;
  python?: string;
  project?: string;
  lock_sha256?: string;
  resources?: { threads?: number; memory_gib?: number; max_minutes?: number };
  platforms?: string[];
  same_conditions?: boolean;
  outputs?: Record<string, boolean>;
}
export interface Attempt {
  machine: string;
  started: number;
  ended?: number | null;
  end?: string | null;
}
export interface PieceOutput {
  name: string;
  bytes: number;
  sha256?: string;
  directory?: boolean;
  where?: string;
  keep_until?: number | null;
}
export interface Batch {
  id: string;
  kind?: "ask" | "command" | null; // null from hosts before command batches: asking
  model?: string; // asking batches
  instruction?: string;
  shape?: BatchShape;
  source?: "web" | "openai";
  trial: boolean;
  trial_of?: number; // a trial: how many pieces the files make in all, unreadable ones included
  created_at: number;
  start_at?: number | null;
  ended_at?: number | null;
  state: BatchState;
  counts: BatchCounts;
  held?: Record<string, string>; // machines taken back while others go on: name -> why (English, for logs)
  waiting_for?: Record<string, string> | { reason: WaitReason; what?: string | null } | unknown[]; // nothing can go on
  machines?: string[]; // devices that finished pieces in the last few minutes
  yielded?: number;
  plan?: string | CommandPlan | null; // asking: the plan's id (null before plans); command: the plan itself
  continued_by?: string[]; // batches that redo some of its pieces another way; their results are folded in here
  rate_per_minute?: number | null;
  eta_s?: number | null;
}
export type PieceState = "waiting" | "done" | "failed" | "unreadable" | "too_long";
export interface BatchPiece {
  n: number;
  place?: string; // asking batches; command batches call it label // where it came from: "合約.pdf", "list.csv, row 3"
  state: PieceState;
  value: string | Record<string, string | null> | null;
  plan?: string | null; // the plan whose way gave this piece its last result
  key?: string;
  label?: string; // command batches: the item's file
  attempts?: Attempt[];
  peak_memory_gib?: number | null;
  outputs?: PieceOutput[];
  batch?: string | null; // the batch it was done in, when a continuing batch did it
  reason?: string | null; // English, for logs
  code?: string | null; // why it did not get done, for the page's words; null when done
  machines?: string[];
}
export interface NewBatch {
  model: string;
  instruction: string;
  shape: BatchShape;
  files: { name: string; data: string }[]; // base64, as the files are
  trial?: boolean;
  chosen?: number[];
  start_at?: number;
  // The same intent sent again gets the same batch back, so a second press or a resend after a lost answer does not
  // make two. One per card as it stands: a change to the card is a new intent.
  intent?: string;
  // Where the work may go: left out, the machines in the pool when it is handed in; named, only those.
  destination?: { scope: "own" } | { scope: "named"; machines: string[] };
}

// Doing some pieces another way is a new plan, started only when its owner says so (docs/web-api.md "批次").
export interface PlanDraft {
  plan: string;
  replaces: string | null;
  spec_hash: string;
  items: { n: number; place: string; code?: string | null }[];
  diff: { instruction?: [string, string] };
}

// A plan as the service fixed it: what the owner approved (docs/web-api.md "批次", work-ledger.md).
export interface Plan {
  id: string;
  spec_hash: string;
  spec: {
    kind: "ask" | "command";
    destination?: { machines?: string[] };
    items?: { id: number }[];
    method?: { instruction?: string; model?: string; shape?: BatchShape; command?: string[] };
  };
  labels?: Record<string, string>; // names for people; written by whoever proposed, not what was approved
  proposed_by?: string;
  replaces?: string | null;
  state?: "proposed" | "approved" | "superseded";
  at?: number;
}

// A machine with no pool yet, and the pool being made from the page (docs/web-api.md, "還沒有池子時").
export type SetupStage = "no_pool" | "creating" | "ready" | "member" | "driver";
export interface SetupModel {
  name: string;
  short: string;
  size_gib: number; // the download
  needs_gib: number | null; // what this machine must lend to start it alone: an estimate until the first start measures it; null where it cannot be told
  starts_gib?: number | null; // what it takes to start; between this and needs_gib its model may stop now and then, and its owner may have the pool all the same (`anyway`)
  fits_here: boolean; // on this machine alone, as it lends now
  shortage?: ShortHere | null; // one that does not fit now, as this machine could make room for it (or none could be made for any: `unfit`); none for one that needs another machine
  downloaded: boolean;
  default: boolean;
}
// What a model lacks on a machine short of memory, and what would make room for it, as the host works it out.
export interface ShortHere {
  available_gib: number;
  lacks_gib: number;
  keep_free_gib: number | null; // kept instead, it fits; null where that would be too little for the machine itself
  effect: "slow" | "stops" | null; // what keeping that little may lead to: a slower computer, or a model stopped again
  closing_helps: boolean | null; // with other programs closed it may fit; null where the host cannot tell: as if it may
  unfit: boolean; // whatever is closed and however little is kept, it does not
}
export interface SetupProblem {
  code: "no_address" | "port_taken" | "local_network_denied" | string;
  message: string;
}
export interface Creating {
  model: string;
  step: "starting" | "downloading" | "measuring";
  done_bytes?: number;
  total_bytes?: number;
  // "held": this machine stepped aside while measuring and carries on by itself; `for` says why (as yielding.for).
  error: { code: string; error: string; for?: string } | null;
  started_at: number;
  step_for_s?: number; // for how long it has stood at this step, by the host's own clock; not from an older host
  doing?: "building" | "layers" | "together" | string; // what of the step is under way, where the host knows
}
// Of a machine in a pool, one being made included, the host says only `stage`, `machine.name`, `models` (none) and `creating`.
export type SetupMaking = Pick<Setup, "stage" | "creating"> & { machine: Pick<Setup["machine"], "name"> };
export interface Setup {
  stage: SetupStage;
  machine: { name: string; system: string; memory_total_gib: number | null; available_gib: number | null; unused?: UnusedCard[] }; // null where the host cannot read its memory, as below
  // cards_gib: what the graphics cards lend, apart from what the owner keeps; null while the host still counts them.
  memory: { keep_free_default_gib: number | null; keep_free_gib: number | null; lend_at_most_gib: number | null; lendable_now_gib: number | null; cards_gib: number | null };
  network: { ready: boolean; problems: SetupProblem[] };
  models: SetupModel[];
  creating: Creating | null;
}
export interface NewPool {
  model: string;
  keep_free_gib?: number | null;
  lend_at_most_gib?: number | null;
  anyway?: boolean; // its owner knows that memory is short: not to be asked again
}
