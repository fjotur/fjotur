// One batch: where it stands in a sentence, a square a piece, what needs a hand, and the results so far.
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { useAct, useApi, useBatch, usePlan } from "../data";
import type { BatchPiece, BatchShape, CommandPlan, PlanDraft } from "../host";
import * as view from "../view";

const SHOWN = 20; // results drawn on the page; the rest are in the export

// Where a batch stands, in one sentence: counts, then the machines out of it, then how long is left.
export function batchLine(t: TFunction, v: view.BatchView): string {
  const counts = [
    t("batch.count.done", { n: v.done }),
    v.running ? t("batch.count.running", { n: v.running }) : "",
    v.waiting ? t("batch.count.waiting", { n: v.waiting }) : "",
    v.failed ? t("batch.count.failed", { n: v.failed }) : "",
    v.unusable ? t("batch.count.unusable", { n: v.unusable }) : "",
  ].filter(Boolean).join(t("listSep"));
  const sep = t("listSep");
  const machines = v.waitReason ? t(`batch.wait.${v.waitReason.reason}`, { what: v.waitReason.what ?? "" })
    : v.waitingFor.length
    ? (v.waitingFor.includes("front") ? t("batch.waitFront")
      : v.waitingFor.includes("pool") ? t("batch.waitPool") : t("batch.waitingFor", { names: v.waitingFor.join(sep) }))
    : v.held.length ? t("batch.held", { held: v.held.join(sep), others: v.others.length ? v.others.join(sep) : t("batch.theOthers") }) : "";
  const eta = v.etaMinutes != null ? t("batch.eta", { n: v.etaMinutes }) : "";
  return [counts, machines, eta].filter(Boolean).join(t("batch.clauseSep"));
}

export function PieceTable({ shape, pieces, limit = SHOWN, home }: { shape: BatchShape; pieces: BatchPiece[]; limit?: number; home?: string }) {
  const { t } = useTranslation();
  const done = pieces.filter((p) => p.state === "done").slice(0, limit);
  const columns = shape.kind === "fields" ? shape.names : [t("batch.text")];
  return (
    <div className={columns.length === 1 ? "pieces one" : "pieces"} role="table" style={{ ["--cols" as string]: columns.length }}>
      <div className="prow th" role="row"><span role="columnheader">{t("batch.place")}</span>{columns.map((c) => <span key={c} role="columnheader">{c}</span>)}</div>
      {done.map((p) => (
        <div className="prow" role="row" key={p.n}>
          <span className="mono" role="cell">{p.place}{home && p.batch && p.batch !== home ? <span className="muted small"> · {t("batch.otherWay")}</span> : null}</span>
          {shape.kind === "fields"
            ? shape.names.map((n) => {
                const v = p.value && typeof p.value === "object" ? p.value[n] : null;
                return <span key={n} role="cell" className={v ? "" : "muted"}>{v || "—"}</span>;
              })
            : <span role="cell" className="clip">{typeof p.value === "string" ? p.value : ""}</span>}
        </div>
      ))}
    </div>
  );
}

function batchIdFromHash(): string {
  const query = location.hash.split("?")[1] ?? "";
  return new URLSearchParams(query).get("id") ?? "";
}

// Has the browser keep a file the page already holds, under its name.
function saveFile(name: string, data: Blob) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(data);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000); // once the browser has surely begun to read it
}

export function BatchDetail() {
  const { t, i18n } = useTranslation();
  const api = useApi();
  const act = useAct();
  const id = batchIdFromHash();
  const { batch, pieces } = useBatch(id);
  const plan = usePlan(batch ? view.planId(batch) : null);
  const [exporting, setExporting] = useState(false);
  const exportIt = async () => {
    setExporting(true);
    const file = await act(() => api.exportBatch(id), (e) => (e.code === "not_whole" ? { key: "batch.exportFailed" } : null));
    if (file) saveFile(file.name, file.data);
    setExporting(false);
  };
  const [retrying, setRetrying] = useState(false);
  const [instruction, setInstruction] = useState("");
  const [draft, setDraft] = useState<PlanDraft | null>(null);
  const [intent, setIntent] = useState(() => crypto.randomUUID());
  if (!batch) return <main className="page"><p className="muted">{t("loading")}</p></main>;
  const v = view.batchView(batch);
  const command = view.isCommand(batch);
  const cplan = view.commandPlan(batch);
  const need = (pieces ?? []).filter((p) => ["failed", "unreadable", "too_long"].includes(p.state));
  const empty = view.emptyFields(batch.shape, pieces ?? []);
  // Pieces a continuing batch redid another way, and where they stand now: done, still failing, or under way.
  const redoneList = (pieces ?? []).filter((p) => p.batch && p.batch !== batch.id);
  const redone = { all: redoneList.length, done: redoneList.filter((p) => p.state === "done").length, failed: redoneList.filter((p) => ["failed", "unreadable", "too_long"].includes(p.state)).length };
  const when = new Date((batch.start_at && batch.state === "scheduled" ? batch.start_at : batch.created_at) * 1000);
  const time = when.toLocaleString(i18n.language, { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
  return (
    <main className="page batch">
      <section className="stack">
        <div className="row spread">
          <h1>{v.title}</h1>
          <div className="row">
            {v.active ? <button onClick={() => act(() => api.cancelBatch(batch.id))}>{t("batch.cancel")}</button> : null}
            {v.failed && !command ? <button onClick={() => act(() => api.retryBatch(batch.id))}>{t("batch.retry", { n: v.failed })}</button> : null}
            {v.failed && !command ? <button onClick={() => { setRetrying(!retrying); setDraft(null); }}>{t("batch.retryWay")}</button> : null}
            {v.done && !command ? <button className="primary" disabled={exporting} onClick={() => void exportIt()}>{exporting ? t("batch.exporting") : t("batch.export", { n: v.done })}</button> : null}
          </div>
        </div>
        <p className="muted small">
          {[command ? t("batch.command") : view.shortName(batch.model), t(`batch.source.${command ? "terminal" : batch.source ?? "web"}`), batch.state === "scheduled" ? t("batch.startsAt", { time }) : time, t(`batch.state.${batch.state}`)].join(" · ")}
        </p>
        <p className="summary">{batchLine(t, v)}{v.active ? t("batch.clauseSep") + t("batch.leave") : ""}</p>
        {retrying && !draft ? (
          <div className="stack retry">
            <label htmlFor="again" className="small muted">{t("batch.retryInstruction")}</label>
            <textarea id="again" className="field area" value={instruction || batch.instruction} onChange={(e) => setInstruction(e.target.value)} />
            <div className="row">
              <button className="small-button primary" disabled={!instruction || instruction === batch.instruction}
                onClick={async () => { const d = await act(() => api.retryDraft(batch.id, instruction)); if (d) { setDraft(d); setIntent(crypto.randomUUID()); } }}>
                {t("batch.seeChange")}
              </button>
            </div>
          </div>
        ) : null}
        {draft ? (
          <div className="plan-card stack">
            <span className="small muted">{t("batch.planReplaces", { hash: draft.spec_hash.slice(0, 8) })}</span>
            {draft.diff.instruction ? (
              <div className="diff">
                <s>{draft.diff.instruction[0]}</s>
                <b>{draft.diff.instruction[1]}</b>
              </div>
            ) : null}
            <span className="small">{t("batch.redoThese", { n: draft.items.length })}<span className="muted">{draft.items.slice(0, 4).map((x) => x.place).join(t("listSep"))}{draft.items.length > 4 ? t("listSep") + "…" : ""}</span></span>
            <div className="row">
              <button className="small-button primary" onClick={async () => { await act(() => api.startPlan(draft.plan, intent)); setDraft(null); setRetrying(false); setInstruction(""); }}>{t("batch.startRedo", { n: draft.items.length })}</button>
              <button className="small-button" onClick={() => setDraft(null)}>{t("batch.keep")}</button>
            </div>
          </div>
        ) : null}
        {redone.all ? (
          <p className="small muted">
            {t("batch.continued", { n: redone.all })}
            {t("batch.clauseSep")}{[redone.done ? t("batch.count.done", { n: redone.done }) : "", redone.failed ? t("batch.redoStillFailed", { n: redone.failed }) : "", redone.all - redone.done - redone.failed ? t("batch.redoRunning", { n: redone.all - redone.done - redone.failed }) : ""].filter(Boolean).join(t("listSep"))}
          </p>
        ) : null}
      </section>

      {plan ? <PlanBeside plan={plan} pieces={pieces ?? []} yielded={batch.yielded ?? 0} home={batch.id} /> : null}
      {cplan ? <CommandBeside plan={cplan} pieces={pieces ?? []} /> : null}

      {pieces ? (
        <section className="stack">
          <div className="squares" role="img" aria-label={batchLine(t, v)}>
            {pieces.map((p) => <i key={p.n} className={p.state} title={`${p.place ?? p.label ?? ""} · ${t(`batch.piece.${p.state}`)}`} />)}
          </div>
          <div className="keys small muted">
            {(["done", "waiting", "failed"] as const).map((s) => <span key={s}><i className={s} />{t(`batch.piece.${s}`)}</span>)}
          </div>
        </section>
      ) : null}

      {need.length ? (
        <section className="stack">
          <h2>{t("batch.toHandle")}</h2>
          <div className="needs">
            {need.map((p) => (
              <div className="need" key={p.n}>
                <span className="mono">{p.place ?? p.label}</span>
                <span className="small">{t(`batch.piece.${p.state}`)}{p.batch && p.batch !== batch.id ? <span className="muted"> · {t("batch.otherWay")}</span> : null}</span>
                <span className="small muted" title={p.reason ?? ""}>{view.reasonKey(p.code) ? t(view.reasonKey(p.code)!) : (p.reason ?? "")}</span>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      {v.done ? (
        <section className="stack">
          <div className="row">
            <h2>{t("batch.results")}</h2>
            {empty.map(([name, n]) => <span key={name} className="small muted">{t("batch.emptyField", { name, n })}</span>)}
          </div>
          {pieces ? (command ? <CommandPieces pieces={pieces} /> : <PieceTable shape={batch.shape ?? { kind: "text" }} pieces={pieces} home={batch.id} />) : null}
          {v.done > SHOWN ? <p className="small muted">{t("batch.moreInExport", { n: v.done - SHOWN })}</p> : null}
        </section>
      ) : null}
    </main>
  );
}

// What was approved beside what happened: the plan the service fixed, and where the pieces really went.
function PlanBeside({ plan, pieces, yielded, home }: { plan: import("../host").Plan; pieces: BatchPiece[]; yielded: number; home: string }) {
  const { t, i18n } = useTranslation();
  const sep = t("listSep");
  const method = plan.spec.method ?? {};
  const allowed = plan.spec.destination?.machines ?? [];
  const went = [...new Set(pieces.flatMap((p) => p.machines ?? []).map(view.machineOf))];
  const outside = went.filter((m) => allowed.length && !allowed.includes(m));
  const redone = pieces.filter((p) => p.batch && p.batch !== home).length;
  const at = plan.at ? new Date(plan.at * 1000).toLocaleString(i18n.language, { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
  const shape = method.shape?.kind === "fields" ? method.shape.names.join(sep) : t("batch.shape.text");
  return (
    <section className="sides">
      <div className="stack">
        <h2>{t("plan.approved")}</h2>
        <div className="facts">
          <span className="k">{t("plan.id")}</span><span className="mono">{plan.spec_hash.slice(0, 8)}{plan.state === "superseded" ? <span className="muted small"> · {t("plan.superseded")}</span> : null}</span>
          <span className="k">{t("plan.by")}</span><span>{t(`plan.proposer.${plan.proposed_by === "owner" ? "owner" : "other"}`)}{at ? ` · ${at}` : ""}</span>
          <span className="k">{t("plan.items")}</span><span>{t("plan.count", { n: plan.spec.items?.length ?? 0 })}</span>
          <span className="k">{t("plan.each")}</span><span>{method.instruction ?? (method.command ?? []).join(" ")}</span>
          <span className="k">{t("plan.back")}</span><span>{shape}</span>
          {method.model ? <><span className="k">{t("model")}</span><span>{view.shortName(method.model)}</span></> : null}
          <span className="k">{t("plan.where")}</span><span>{allowed.length ? allowed.join(sep) : t("batch.where.pool")}</span>
        </div>
      </div>
      <div className="stack">
        <h2>{t("plan.actual")}</h2>
        <div className="facts">
          <span className="k">{t("plan.wentTo")}</span><span>{went.length ? went.join(sep) : "—"}{outside.length ? <b> · {t("plan.outside", { names: outside.join(sep) })}</b> : null}</span>
          <span className="k">{t("plan.yielded")}</span><span>{t("plan.times", { n: yielded })}</span>
          {redone ? <><span className="k">{t("plan.redone")}</span><span>{t("plan.count", { n: redone })}</span></> : null}
          <span className="k">{t("plan.checked")}</span><span>{t("plan.notChecked")}</span>
        </div>
      </div>
    </section>
  );
}

// A command batch's plan beside what happened: the command and what it ran with, and where items went.
function CommandBeside({ plan, pieces }: { plan: CommandPlan; pieces: BatchPiece[] }) {
  const { t } = useTranslation();
  const sep = t("listSep");
  const went = [...new Set(pieces.flatMap((p) => p.machines ?? []).map(view.machineOf))];
  const attempts = pieces.reduce((sum, p) => sum + (p.attempts?.length ?? 0), 0);
  const taken = pieces.reduce((sum, p) => sum + (p.attempts ?? []).filter((a) => a.end && a.end !== "done" && a.end !== "failed").length, 0);
  const peak = Math.max(0, ...pieces.map((p) => p.peak_memory_gib ?? 0));
  const r = plan.resources ?? {};
  return (
    <section className="sides">
      <div className="stack">
        <h2>{t("plan.approved")}</h2>
        <div className="facts">
          <span className="k">{t("batch.command")}</span><span className="mono">{view.commandText(plan)}</span>
          <span className="k">{t("plan.code")}</span><span className="mono">{(plan.code_sha256 ?? "").slice(0, 8)}{plan.python ? ` · Python ${plan.python}` : ""}</span>
          <span className="k">{t("plan.resources")}</span><span>{t("plan.perItem", { threads: r.threads ?? 1, gib: r.memory_gib ?? "?", minutes: r.max_minutes ?? "?" })}</span>
          <span className="k">{t("plan.platforms")}</span><span>{(plan.platforms ?? []).join(sep) || "—"}</span>
          <span className="k">{t("plan.same")}</span><span>{plan.same_conditions ? t("plan.sameYes") : t("plan.sameNo")}</span>
          <span className="k">{t("plan.outputs")}</span><span className="mono">{Object.keys(plan.outputs ?? {}).join(sep) || "—"}</span>
        </div>
      </div>
      <div className="stack">
        <h2>{t("plan.actual")}</h2>
        <div className="facts">
          <span className="k">{t("plan.wentTo")}</span><span>{went.length ? went.join(sep) : "—"}</span>
          <span className="k">{t("plan.attempts")}</span><span>{t("plan.times", { n: attempts })}{taken ? ` · ${t("plan.takenBack", { n: taken })}` : ""}</span>
          <span className="k">{t("plan.peak")}</span><span>{peak ? view.size(Math.round(peak * 2 ** 30)) : "—"}</span>
          <span className="k">{t("plan.checked")}</span><span>{t("plan.notChecked")}</span>
        </div>
      </div>
    </section>
  );
}

// Each item of a command batch: its file, where it ran, how many tries, what it wrote and where that is kept.
function CommandPieces({ pieces, limit = SHOWN }: { pieces: BatchPiece[]; limit?: number }) {
  const { t } = useTranslation();
  const sep = t("listSep");
  const done = pieces.filter((p) => p.state === "done").slice(0, limit);
  return (
    <div className="pieces" role="table" style={{ ["--cols" as string]: 3 }}>
      <div className="prow th" role="row"><span role="columnheader">{t("batch.place")}</span><span role="columnheader">{t("plan.ranOn")}</span><span role="columnheader">{t("plan.attempts")}</span><span role="columnheader">{t("plan.outputs")}</span></div>
      {done.map((p) => (
        <div className="prow" role="row" key={p.n}>
          <span className="mono" role="cell">{p.label ?? p.place}</span>
          <span role="cell">{(p.machines ?? []).map(view.machineOf).join(sep) || "—"}</span>
          <span role="cell" className="muted">{p.attempts?.length ?? 0}</span>
          <span role="cell" className="small">{(p.outputs ?? []).map((o) => `${o.name}${o.directory ? "/" : ""} ${view.size(o.bytes)} · ${o.where ?? ""}`).join(sep) || "—"}</span>
        </div>
      ))}
    </div>
  );
}
