// A machine with no pool yet: pick a model, say how much memory to keep, and make the pool, without a terminal.
// Then the same screen follows the host through starting, downloading and measuring (docs/web-api.md, "還沒有池子時").
import { useState, type Dispatch, type SetStateAction } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { ApiError } from "../api";
import { useApi, usePoolView, useSetup } from "../data";
import type { Creating, NewPool, Setup as SetupData } from "../host";
import { heldForMemory, serveRefused, setupLendable, setupLost } from "../view";
import { memoryShortText, paceText, useDownloadPace } from "../parts";

const STEPS: Creating["step"][] = ["starting", "downloading", "measuring"];
const GIB = 2 ** 30;
const gib = (n: number) => (Math.round(n * 10) / 10).toString();

interface Chosen { model: string | null; keepText: string | null } // null: not touched yet

export function Setup() {
  const { setup, answeredAt } = useSetup();
  // What was chosen stays while the pool is being made: a machine found not to have the memory now goes back to choosing.
  const chosen = useState<Chosen>({ model: null, keepText: null });
  if (!setup) return null;
  return setup.stage === "creating" ? <Making setup={setup} answeredAt={answeredAt} /> : <Choose setup={setup} chosen={chosen} />;
}

function useCreate() {
  const api = useApi();
  const client = useQueryClient();
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const [short, setShort] = useState(false); // refused for want of memory
  const create = async (pool: NewPool) => {
    setBusy(true);
    setFailed(null);
    setShort(false);
    try {
      await api.createPool(pool);
      await client.invalidateQueries({ queryKey: ["setup"] });
    } catch (e) {
      const code = e instanceof ApiError ? e.code : "";
      const refused = e instanceof ApiError ? serveRefused(code, e.data, pool.model) : null;
      setShort(code === "does_not_fit");
      setFailed(refused ? t(refused.key, refused.vars ?? {}) : code === "network_not_ready" ? t("setup.net.title") : code === "nothing_to_lend" ? t("setup.err.nothing_to_lend") : t("errorGeneric", { msg: (e as Error).message }));
    } finally {
      setBusy(false);
    }
  };
  return { create, busy, failed, short };
}

function Choose({ setup, chosen: [chosen, setChosen] }: { setup: SetupData; chosen: [Chosen, Dispatch<SetStateAction<Chosen>>] }) {
  const { t } = useTranslation();
  const { create, busy, failed, short } = useCreate();
  const [first] = useState((setup.models.find((m) => m.default) ?? setup.models[0])?.name ?? ""); // (stays as first shown)
  const model = chosen.model ?? first;
  const keepText = chosen.keepText ?? (setup.memory.keep_free_gib === null ? "" : String(setup.memory.keep_free_gib));
  const setModel = (name: string) => setChosen((was) => ({ ...was, model: name }));
  const setKeepText = (text: string) => setChosen((was) => ({ ...was, keepText: text }));
  const keep = keepText.trim() === "" ? null : Number(keepText);
  const keepOk = keep === null || (Number.isFinite(keep) && keep >= 0 && keep <= setup.machine.memory_total_gib);
  const lendable = setupLendable(setup.memory, keepOk ? keep : null);
  // Asked for before the host had counted what this machine lends, and then found not to fit: said here, where to choose again.
  const before = setup.creating?.error;
  const refused = before && !busy ? serveRefused(before.code, { short_gib: before.short_gib }, setup.creating!.model) : null;
  const said = failed ?? (refused ? t(refused.key, refused.vars ?? {}) : null);
  const ready = setup.network.ready && keepOk && Boolean(model) && !busy;
  return (
    <main className="page setup">
      <section className="stack">
        <h1>{t("setup.title")}</h1>
        <span className="muted">{setup.machine.name} · {gib(setup.machine.memory_total_gib)} GB</span>
      </section>
      {setup.network.problems.length ? (
        <section className="stack" role="alert">
          {setup.network.problems.map((p) => (
            <p key={p.code} className="key-text">{t(`setup.net.${p.code}`, { msg: p.message, defaultValue: p.message })}</p>
          ))}
        </section>
      ) : null}
      <section className="stack">
        <h2>{t("setup.model")}</h2>
        <div className="picks" role="radiogroup" aria-label={t("setup.model")}>
          {setup.models.map((m) => (
            <label key={m.name} className="pick">
              <input type="radio" name="model" value={m.name} checked={model === m.name} onChange={() => setModel(m.name)} />
              <span className="name">{m.short}</span>
              <span className="muted small">{m.downloaded ? t("setup.downloaded") : t("setup.size", { gib: gib(m.size_gib) })}</span>
              <span className={m.needs_gib <= lendable ? "small" : "small muted"}>{t(m.needs_gib <= lendable ? "setup.fits" : "setup.needsMore")}</span>
            </label>
          ))}
        </div>
      </section>
      <section className="stack">
        <h2>{t("memoryTitle")}</h2>
        {short || refused ? <p className="muted">{t("setup.heldMemory")}</p> : null}
        <label className="keep">
          <span className="name">{t("keepFree")}</span>
          <input className="field" type="number" min={0} max={setup.machine.memory_total_gib} step={1} inputMode="decimal"
            value={keepText} placeholder={gib(setup.memory.keep_free_default_gib)} aria-invalid={!keepOk}
            onChange={(e) => setKeepText(e.target.value)} />
          <span className="small">GB</span>
        </label>
        <span>{t("setup.lend", { gib: gib(lendable) })}</span>
      </section>
      <div className="row">
        <button className="primary" disabled={!ready} onClick={() => { setChosen({ model, keepText }); void create({ model, keep_free_gib: keep, lend_at_most_gib: setup.memory.lend_at_most_gib }); }}>
          {t("setup.create")}
        </button>
        {said ? <span className="key-text" role="alert">{said}</span> : null}
      </div>
    </main>
  );
}

function Making({ setup, answeredAt }: { setup: SetupData; answeredAt: number }) {
  const { t } = useTranslation();
  const { create, busy, failed } = useCreate();
  const making = setup.creating;
  const current = making ? STEPS.indexOf(making.step) : 0;
  const short = setup.models.find((m) => m.name === making?.model)?.short ?? making?.model ?? "";
  const lost = setupLost(true, answeredAt, Date.now() / 1000);
  const error = making?.error;
  // Stepping aside is not a failure: it carries on by itself, so there is nothing to retry.
  const held = error?.code === "held";
  const pace = useDownloadPace(making?.model ?? "", making?.step === "downloading" ? making.done_bytes : undefined, making?.total_bytes);
  const retry = () => making && create({ model: making.model });
  return (
    <main className="page setup">
      <h1>{t("setup.making")}</h1>
      <ol className="making" aria-live="polite">
        {STEPS.map((step, i) => (
          <li key={step} className={i < current ? "done" : i === current ? (error && !held ? "stuck" : "on") : ""}>
            <span className="dot" />
            <div className="stack grow">
              <span>{t(`setup.step.${step}`, { model: short })}</span>
              {step === "downloading" && i === current && making?.total_bytes ? (
                <>
                  <div className="bar"><div className="fill key" style={{ width: `${Math.round((100 * (making.done_bytes ?? 0)) / making.total_bytes)}%` }} /></div>
                  <span className="muted small">{t("setup.downloadedOf", { done: gib((making.done_bytes ?? 0) / GIB), total: gib(making.total_bytes / GIB) })}{pace && !error ? ` · ${paceText(t, pace)}` : ""}</span>
                </>
              ) : null}
            </div>
          </li>
        ))}
      </ol>
      {held && !lost ? (
        <div className="stack" aria-live="polite">
          <p>{error!.for ? t("setup.held", { why: t(`heldFor.${error!.for}`, { defaultValue: error!.for }) }) : t("setup.heldPlain")}</p>
          {error!.for === "memory" ? <KeepLess /> : null}
        </div>
      ) : error || lost ? (
        <div className="stack" role="alert">
          <p className="key-text">
            {lost ? t("setup.err.lost") : t(`setup.err.${error!.code}`, { msg: error!.error, defaultValue: error!.error })}
          </p>
          {error?.code === "cannot_join" ? (
            // Turned away by the meeting point: trying again gives the same answer, so the way on is a report.
            <div className="row"><a className="button" href="https://github.com/fjotur/fjotur/issues/new" target="_blank" rel="noreferrer">{t("setup.report")}</a></div>
          ) : error && error.code !== "nothing_to_lend" ? (
            <div className="row">
              <button className="primary" disabled={busy} onClick={retry}>{t("retry")}</button>
              {failed ? <span className="key-text">{failed}</span> : null}
            </div>
          ) : null}
        </div>
      ) : null}
    </main>
  );
}

// Held for memory while making the pool: the owner keeps more than is free. The page that holds "Keep for myself" is not
// reachable until the pool is made, so the field is here; a lower amount lets measuring go on.
function KeepLess() {
  const { t, i18n } = useTranslation();
  const api = useApi();
  const client = useQueryClient();
  // The setup answer says nothing of it once the pool is being made. Where the machine's own report does not either, there is
  // still the field to fill in.
  const status = usePoolView().status;
  const memory = status?.yield?.memory ?? null;
  const [changedAt, setChangedAt] = useState(0);
  const { short, againAt } = heldForMemory(status, changedAt);
  const clock = new Intl.DateTimeFormat(i18n.language, { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
  const save = async (text: string) => {
    const v = text.trim() === "" ? null : Number(text);
    if (v !== null && (!Number.isFinite(v) || v < 0 || v > (memory?.total_gib ?? Infinity))) return;
    if (memory && v === memory.keep_free_gib) return;
    await api.setYield({ keep_free_gib: v });
    setChangedAt(Date.now() / 1000);
    await client.invalidateQueries({ queryKey: ["status"] });
  };
  return (
    <div className="stack">
      {againAt !== null ? <p>{t("setup.again", { time: clock.format(againAt * 1000) })}</p> : null}
      <p className="muted">{t("setup.heldMemory")}</p>
      <label className="keep">
        <span className="name">{t("keepFree")}</span>
        <input className="field" type="number" min={0} max={memory?.total_gib ?? undefined} step={1} inputMode="decimal"
          key={`keep-${memory?.keep_free_gib}`} defaultValue={memory?.keep_free_gib ?? ""} placeholder={memory?.keep_free_default_gib == null ? undefined : gib(memory.keep_free_default_gib)}
          onBlur={(e) => save(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }} />
        <span className="small">GB</span>
      </label>
      <span className="muted small" aria-live="polite">{short ? memoryShortText(t, short) : null}</span>
    </div>
  );
}
