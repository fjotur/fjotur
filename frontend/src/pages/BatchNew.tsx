// Hand in a batch: the files, what to do with each, what to get back, which model; three tried first, then the rest.
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { useApi, useBatch, useNotice, usePoolView } from "../data";
import type { BatchPiece, BatchShape } from "../host";
import * as view from "../view";
import { PieceTable } from "./BatchDetail";

const MOST_BYTES = 256 * 2 ** 20; // the host takes at most this much in one hand-in

function base64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).replace(/^data:[^,]*,/, ""));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

export function BatchNew() {
  const { t } = useTranslation();
  const api = useApi();
  const { setNotice } = useNotice();
  const { models, machines, labelOf } = usePoolView();
  const runnable = models.filter((m) => m.running);
  const [files, setFiles] = useState<File[]>([]);
  const [over, setOver] = useState(false);
  const [instruction, setInstruction] = useState("");
  const [kind, setKind] = useState<"text" | "fields">("fields");
  const [names, setNames] = useState<string[]>([]);
  const [field, setField] = useState("");
  const [model, setModel] = useState("");
  const [when, setWhen] = useState<"now" | "tonight">("now");
  const [only, setOnly] = useState<string[] | null>(null); // null: any machine of the pool; else just these
  const [trialId, setTrialId] = useState("");
  // One intent for the trial and one for the whole batch, made anew whenever anything on the card changes.
  const fresh = () => ({ trial: crypto.randomUUID(), whole: crypto.randomUUID() });
  const [intent, setIntent] = useState(fresh);
  const [busy, setBusy] = useState(false);
  const { batch: trial, pieces } = useBatch(trialId);
  const chosen = model || runnable[0]?.name || "";
  const where = [...new Set((runnable.find((m) => m.name === chosen)?.devices ?? []).map(view.machineOf))];
  const bytes = files.reduce((sum, f) => sum + f.size, 0);
  const shape: BatchShape = kind === "fields" ? { kind, names } : { kind };
  const ready = files.length > 0 && instruction.trim() && chosen && (kind === "text" || names.length > 0) && bytes <= MOST_BYTES && (only === null || only.length > 0);
  const trialDone = trial && !["scheduled", "running", "waiting_for"].includes(trial.state);
  // The three tried, if nothing changed, count as done when the whole batch comes in.
  const rest = trial?.trial_of != null && trial.trial_of > trial.counts.total ? trial.trial_of - trial.counts.total : null;

  useEffect(() => setIntent(fresh()), [files, instruction, kind, names, model, when, only]);

  const add = (list: FileList | null) => {
    if (!list) return;
    setFiles((now) => [...now, ...Array.from(list).filter((f) => !now.some((g) => g.name === f.name && g.size === f.size))]);
    setTrialId("");
  };
  const addField = () => {
    const name = field.trim();
    if (name && !names.includes(name)) setNames([...names, name]);
    setField("");
  };

  async function hand(trialOnly: boolean) {
    setBusy(true);
    try {
      const data = await Promise.all(files.map(async (f) => ({ name: f.webkitRelativePath || f.name, data: await base64(f) })));
      const start_at = !trialOnly && when === "tonight" ? view.nextAt(Date.now() / 1000, 23) : undefined;
      const batch = await api.submitBatch({ model: chosen, instruction: instruction.trim(), shape, files: data, trial: trialOnly, start_at, intent: trialOnly ? intent.trial : intent.whole, destination: only ? { scope: "named", machines: only } : undefined });
      if (trialOnly) setTrialId(batch.id);
      else location.hash = `#/batch?id=${encodeURIComponent(batch.id)}`;
    } catch (e) {
      setNotice({ key: "errorGeneric", vars: { msg: (e as Error).message } });
    }
    setBusy(false);
  }

  return (
    <main className="page batch-new">
      <section className="stack">
        <h1>{t("batch.new")}</h1>
        <label
          className={`drop${over ? " over" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files); }}
        >
          <input type="file" multiple className="sr" onChange={(e) => add(e.target.files)} />
          {files.length ? (
            <>
              <span className="big">{t("batch.fileCount", { n: files.length, size: view.size(bytes) })}</span>
              <span className="small muted">{files.slice(0, 4).map((f) => f.name).join(t("listSep"))}{files.length > 4 ? t("listSep") + "…" : ""}</span>
              {bytes > MOST_BYTES ? <span className="small">{t("batch.tooBig")}</span> : null}
              {where.length ? <span className="small">{t("batch.dataGoesTo", { names: (only ? where.filter((w) => only.includes(w)) : where).map(labelOf).join(t("listSep")) })}</span> : null}
            </>
          ) : (
            <span className="big">{t("batch.drop")}</span>
          )}
        </label>
      </section>

      <section className="stack">
        <h2>{t("batch.instruction")}</h2>
        <label className="sr" htmlFor="instruction">{t("batch.instruction")}</label>
        <textarea id="instruction" className="field area" value={instruction} onChange={(e) => { setInstruction(e.target.value); setTrialId(""); }} />
        <div className="chips" role="radiogroup" aria-label={t("batch.shape.label")}>
          {(["text", "fields"] as const).map((k) => (
            <button key={k} type="button" role="radio" aria-checked={kind === k} className={`chip${kind === k ? " on" : ""}`} onClick={() => { setKind(k); setTrialId(""); }}>{t(`batch.shape.${k}`)}</button>
          ))}
        </div>
        {kind === "fields" ? (
          <div className="chips">
            {names.map((n) => (
              <button key={n} type="button" className="chip on" aria-label={t("batch.removeField", { name: n })} onClick={() => { setNames(names.filter((x) => x !== n)); setTrialId(""); }}>{n} ×</button>
            ))}
            <input className="chip-input" value={field} placeholder={t("batch.addField")} aria-label={t("batch.addField")}
              onChange={(e) => setField(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !view.composing(e.nativeEvent)) { e.preventDefault(); addField(); setTrialId(""); } }} onBlur={addField} />
          </div>
        ) : null}
      </section>

      <section className="stack">
        <h2>{t("model")}</h2>
        {runnable.length ? (
          <select className="field narrow-select" value={chosen} onChange={(e) => { setModel(e.target.value); setTrialId(""); }} aria-label={t("model")}>
            {runnable.map((m) => <option key={m.name} value={m.name}>{view.shortName(m.name)}</option>)}
          </select>
        ) : <p className="muted">{t("noModel")}</p>}
      </section>

      <section className="stack">
        <h2>{t("batch.where.title")}</h2>
        <div className="chips" role="radiogroup" aria-label={t("batch.where.title")}>
          <button type="button" role="radio" aria-checked={only === null} className={`chip${only === null ? " on" : ""}`} onClick={() => { setOnly(null); setTrialId(""); }}>{t("batch.where.pool")}</button>
          <button type="button" role="radio" aria-checked={only !== null} className={`chip${only !== null ? " on" : ""}`} onClick={() => { setOnly(machines.map((m) => m.name)); setTrialId(""); }}>{t("batch.where.only")}</button>
        </div>
        {only !== null ? (
          <div className="chips">
            {machines.map((m) => (
              <button key={m.name} type="button" className={`chip${only.includes(m.name) ? " on" : ""}`} aria-pressed={only.includes(m.name)}
                onClick={() => { setOnly(only.includes(m.name) ? only.filter((n) => n !== m.name) : [...only, m.name]); setTrialId(""); }}>{m.label}</button>
            ))}
          </div>
        ) : null}
      </section>

      <section className="stack">
        <div className="row">
          <h2>{t("batch.try")}</h2>
          {trial && !trialDone ? <span className="small muted" role="status">{t("batch.trying")}</span> : null}
        </div>
        {trialDone && pieces ? <PieceTable shape={trial.shape ?? { kind: "text" }} pieces={pieces as BatchPiece[]} /> : null}
        <div className="row">
          {trialDone ? (
            <>
              <button className="primary" disabled={busy || !ready} onClick={() => hand(false)}>{rest ? t("batch.startRest", { n: rest }) : t("batch.start")}</button>
              <select className="field" value={when} onChange={(e) => setWhen(e.target.value as "now" | "tonight")} aria-label={t("batch.when.label")}>
                <option value="now">{t("batch.when.now")}</option>
                <option value="tonight">{t("batch.when.tonight")}</option>
              </select>
              <button disabled={busy || !ready} onClick={() => hand(true)}>{t("batch.tryAgain")}</button>
            </>
          ) : (
            <button className="primary" disabled={busy || !ready || Boolean(trial)} onClick={() => hand(true)}>{t("batch.try")}</button>
          )}
        </div>
      </section>
    </main>
  );
}
