import { useTranslation } from "react-i18next";
import { useApi, useAct, useNotice, usePoolView } from "../data";
import * as view from "../view";
import { measuringText, paceText, useDownloadPace } from "../parts";
import { Download, Icon, MODEL_ICONS, Play, Trash2 } from "../icons";

export function Models() {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  const { setNotice } = useNotice();
  const { machines, models, summary, labelOf } = usePoolView();
  // A tool connected before keeps the length it was written with, so a change says to write it again.
  const chooseContext = async (name: string, tokens: number) => {
    if (await act(() => api.setContext(name, tokens))) setNotice({ key: "ctx.reconnect" });
  };
  const own = machines.find((m) => m.own);
  const switching = models.some((m) => m.switching?.state === "loading");
  // The pool answers nothing while the other model loads, so it is asked about first.
  const run = async (name: string) => {
    const was = models.find((m) => m.running);
    if (was && !window.confirm(t("serve.confirm", { model: view.shortName(name), was: view.shortName(was.name) }))) return;
    if (await act(() => api.serveModel(name), (e) => view.serveRefused(e.code, e.data, name))) setNotice({ key: "ctx.reconnect" });
  };
  const singleMax = machines.reduce((n, m) => Math.max(n, m.lentBytes || 0), 0) || null;
  const scale = Math.max(summary.lentBytes || 0, ...models.map((m) => m.size || 0)) || 1;
  return (
    <main className="page">
      <section className="row spread">
        <h1>{t("modelsTitle")}</h1>
        <span className="muted small">{summary.lentBytes ? t("capacity", { lent: view.gib(summary.lentBytes), disk: view.gib(own?.diskFree) ?? "—" }) : t("capacityNone", { disk: view.gib(own?.diskFree) ?? "—" })}</span>
      </section>
      <section className="list">
        {models.map((m) => {
          // Until devices report how far they have loaded, loading has no percentage to show.
          const state = m.measuring ? measuringText(t, m.measuring)
            : m.running ? (m.warmth ? (m.warmth.state === "warming" && m.warmth.progress == null ? t("unitLoadingUnknown") : t(`m.${m.warmth.state}`, { pct: m.warmth.progress ?? 0 })) : t("m.running"))
            : m.switching?.state === "loading" ? t("serve.loading")
            : m.downloading ? t("m.downloading", { pct: m.downloading.pct ?? 0 })
            : m.failed ? (m.failed.noRoom ? t("m.noRoom", { missing: view.gib(m.failed.missingBytes) }) : t("m.failed"))
            : m.switching?.state === "went_back" ? t("serve.wentBack", { model: view.shortName(m.switching.to) })
            : m.short ? (m.short.machine ? t("m.lendMore", { machine: labelOf(m.short.machine), more: view.gib(m.short.bytes) }) : t("m.anotherMachine", { more: view.gib(m.short.bytes) }))
            : m.ready.length ? t("m.ready") : t("m.unknown");
          // On a member the buttons stay: pressing one says which machine the change is made on.
          const canChange = !m.downloading;
          const drawn = m.running ? MODEL_ICONS.running : m.downloading ? MODEL_ICONS.downloading : m.failed ? MODEL_ICONS.failed : m.ready.length ? MODEL_ICONS.ready : MODEL_ICONS.missing;
          return (
            <div className={`model hover-actions${m.running ? " running" : m.ready.length ? "" : " absent"}`} key={m.name}>
              <span className="kind" aria-hidden="true"><Icon of={drawn} /></span>
              <div>
                <div className="name">{view.shortName(m.name)}</div>
                <div className="muted small">{[view.gib(m.size), m.running && m.kept && !(m.context && m.contexts.length) ? t("m.kept", { count: m.kept }) : null].filter(Boolean).join(" · ")}</div>
                {m.running && m.context && m.contexts.length ? (
                  <select className="small-select" aria-label={t("ctx.label")} value={m.context} onChange={(e) => chooseContext(m.name, Number(e.target.value))}>
                    {m.contexts.some((c) => c.tokens === m.context) ? null : <option value={m.context}>{view.contextLabel(m.context)}</option>}
                    {m.contexts.map((c) => (
                      <option key={c.tokens} value={c.tokens} disabled={!c.fits} title={c.why ?? undefined}>
                        {c.fits ? [c.seats ? t("ctx.seats", { size: view.contextLabel(c.tokens), seats: c.seats }) : view.contextLabel(c.tokens), c.kept ? t("m.kept", { count: c.kept }) : null].filter(Boolean).join(" · ")
                          : c.fileMost ? t("ctx.fileMost", { size: view.contextLabel(c.tokens), most: view.contextLabel(c.fileMost) })
                          : c.short ? t("ctx.short", { size: view.contextLabel(c.tokens), more: view.gib(c.short.bytes) })
                          : t("ctx.noFit", { size: view.contextLabel(c.tokens) })}
                      </option>
                    ))}
                  </select>
                ) : null}
              </div>
              <div className="bar" role="img" aria-label={state}>
                <span className={m.running ? "fill key" : "fill"} style={{ width: `${Math.min(100, ((m.size || 0) / scale) * 100)}%` }} />
                {singleMax ? <span className="mark" style={{ left: `${Math.min(100, (singleMax / scale) * 100)}%` }} /> : null}
              </div>
              {m.downloading ? <Downloading name={m.name} at={m.downloading} text={state} /> : <span className={`small ${m.running ? "key-text" : "muted"}`} title={m.switching?.state === "went_back" ? m.switching.why ?? undefined : undefined}>{state}</span>}
              <div className="actions">
                {canChange ? (own && m.ready.includes(own.name)
                  ? <button className="small-button" onClick={() => act(() => api.removeModel(m.name))}><Icon of={Trash2} />{t("remove")}</button>
                  : <button className={`small-button${m.ready.length ? "" : " primary"}`} onClick={() => act(() => api.downloadModel(m.name))}><Icon of={Download} />{t("download")}</button>) : null}
                {canChange && m.ready.length && !m.running && !m.measuring && !m.onlyServed
                  ? <button className="small-button shown" disabled={switching} onClick={() => run(m.name)}><Icon of={Play} />{t("serve.run")}</button> : null}
              </div>
            </div>
          );
        })}
      </section>
    </main>
  );
}

// A download in progress: how far, and once two readings say it, how fast and how long the rest takes.
function Downloading({ name, at, text }: { name: string; at: { machine: string; doneBytes?: number; totalBytes?: number }; text: string }) {
  const { t } = useTranslation();
  const pace = useDownloadPace(`${at.machine}/${name}`, at.doneBytes, at.totalBytes);
  return <span className="small muted stack-tight"><span>{text}</span>{pace ? <span>{paceText(t, pace)}</span> : null}</span>;
}
