import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useAct, useApi, useBatches, useKeepLess, usePoolView } from "../data";
import { batchLine } from "./BatchDetail";
import { Ask, PoolStrip, StoppedForMemory, TakenOut, UpdateLinked, ago, diskText, measuringText, shortText, unitLoadText, warmthText } from "../parts";
import { Icon, LINK_ICONS, Plus, STATE_ICONS, kindIcon } from "../icons";
import * as view from "../view";

export function Overview() {
  const { t } = useTranslation();
  const { machines, models, summary, driver, noPool, poolStale, isDriver, otherVersions, driverVersion, labelOf } = usePoolView();
  const { batches } = useBatches();
  const api = useApi();
  const act = useAct();
  const keepLess = useKeepLess();
  const [asking, setAsking] = useState<string | null>(null); // the machine to be taken out, once that is confirmed
  const running = models.find((m) => m.running) || null;
  const writing = machines.some((m) => m.computing);
  const measuring = models.find((m) => m.measuring) || null;
  // Nothing runs: the pool's own model that does not, and what would make it or why.
  // A machine that stopped it for memory says so on its own row: it is there, and no device is waited for.
  const saidBelow = (m: view.ModelView) => view.unplacedLine(m)?.key === "m.waitingDevices" && !m.failed && view.stoppedForMemory(machines).length > 0;
  const down = running ? null : models.find((m) => m.whyNot && !m.measuring && !saidBelow(m)) || null;
  const downWhy = down && (down.failed?.disconnected ? diskText(t, machines.find((m) => m.own)?.name === down.failed.machine ? null : labelOf(down.failed.machine)) : down.short ? shortText(t, down.short, labelOf) : t(view.unplacedLine(down)!.key));
  const leaving = machines.find((m) => m.name === asking)?.units.length ?? 0; // the whole machine goes, not the row it was asked at
  const title = summary.lentBytes != null && summary.largest && noPool !== "taken_out"
    ? t("summary", { devices: summary.devices, lent: view.gib(summary.lentBytes), largest: view.shortName(summary.largest) })
    : t("summaryShort", { devices: summary.devices });
  const now = Date.now() / 1000;
  const wifi = view.wifiInLine(machines, running);
  // What the pool is doing: batches under way, and those that ended in the last hour.
  const continuing = new Set((Array.isArray(batches) ? batches : []).flatMap((b) => b.continued_by ?? []));
  const doing = (Array.isArray(batches) ? batches : []).filter((b) => !continuing.has(b.id)).filter((b) => !b.trial && (["scheduled", "running", "waiting_for"].includes(b.state) || (b.ended_at && now - b.ended_at < 3600)));
  return (
    <main className="page">
      <section className="hero">
        <div className="row spread">
          <h1>{title}</h1>
          <div className="row">
            {/* Taken out of the pool, there is none here to add one to: that is done on the driver, as the words below say. */}
            {noPool === "taken_out" ? null : <a className={batches !== null && isDriver ? "button" : "button primary"} href="#/add"><Icon of={Plus} />{t("addDevice")}</a>}
            {batches !== null && isDriver ? <a className="button primary" href="#/batch-new">{t("batch.new")}</a> : null}
          </div>
        </div>
        {running?.layerRanges ? (
          <div className="hero-model">
            <div className="row spread">
              <span className="hero-name">{view.shortName(running.name)}</span>
              {/* Loading is said here, beside the name, rather than on a line of its own below. */}
              {!writing && running.warmth?.state === "warming"
                ? <span className="small state loaded"><Icon of={STATE_ICONS.loaded} />{warmthText(t, running.warmth)}</span>
                : <span className={`small state ${writing ? "computing" : "idle"}`}><Icon of={STATE_ICONS[writing ? "computing" : "idle"]} />{t(writing ? "state.computing" : "state.idle")}</span>}
            </div>
            <PoolStrip model={running} machines={machines} />
          </div>
        ) : null}
      </section>
      {(running?.warmth && !running.layerRanges) || measuring || wifi.length || poolStale || noPool || otherVersions.length || down ? (
        <div className="notes">
          {down ? <p>{view.shortName(down.name)} · {downWhy}</p> : null}
          {otherVersions.length ? (
            <p><UpdateLinked line="otherVersions" values={{ list: otherVersions.map((m) => `${labelOf(m.name)} ${m.version ?? t("versionUnknown")}`).join(t("listSep")), version: driverVersion, driver: driver ? labelOf(driver) : "?" }} /></p>
          ) : null}
          {measuring?.measuring ? <p className="muted">{view.shortName(measuring.name)} · {measuringText(t, measuring.measuring)}</p> : null}
          {running?.warmth && !running.layerRanges ? <p className="muted">{view.shortName(running.name)} · {warmthText(t, running.warmth)}</p> : null}
          {wifi.length ? <p className="muted">{t("wifiNotice", { names: wifi.map(labelOf).join(t("listSep")) })}</p> : null}
          {poolStale ? <p className="muted">{t("poolStale", { driver: labelOf(poolStale.via), ago: ago(t, poolStale.age) })}</p> : null}
          {noPool === "taken_out" ? <TakenOut /> : noPool ? <p className="muted">{t(`noPool.${noPool}`, { driver: driver ? labelOf(driver) : "?" })}</p> : null}
        </div>
      ) : null}
      {doing.length ? (
        <section className="stack">
          <div className="row spread"><h2>{t("batch.doing")}</h2><a className="small muted" href="#/work">{t("work.seeAll")}</a></div>
          <div className="doing">
            {doing.map((b) => {
              const v = view.batchView(b);
              const shown = v.total - v.unusable || 1;
              return (
                <a className="job" key={b.id} href={`#/batch?id=${encodeURIComponent(b.id)}`}>
                  <span className="name">{v.title}</span>
                  <span className={`small right state ${b.state === "running" && !v.held.length ? "computing" : ""}`}>{t(`batch.state.${b.state}`)}</span>
                  <span className="bar" aria-hidden="true"><i className="done" style={{ width: `${(v.done / shown) * 100}%` }} /><i className="failed" style={{ width: `${(v.failed / shown) * 100}%` }} /></span>
                  <span className="small muted line">{batchLine(t, v)}</span>
                </a>
              );
            })}
          </div>
        </section>
      ) : null}
      <section className="list" aria-label={t("devices")}>
        {machines.flatMap((m) => {
          const units = m.units.length ? m.units : [{ name: m.name, kind: null, hardware: null, commands: false, state: m.state, waitingFor: null, lentBytes: null, jobs: null, computing: m.computing, loaded: m.loaded }];
          const names = view.unitLabels(units, (kind) => t(`kind.${kind}`, { defaultValue: kind }));
          return units.map((u, i) => {
            // A machine that lends nothing is in the pool but has nothing to be idle or busy with.
            const rowState = view.unitState(m, u);
            // It holds layers of the model, and is not done loading them.
            const loading = rowState === "loaded" && !u.commands && running?.warmth?.state === "warming" && running.warmth.devices[u.name] && !view.unitLoad(running.warmth.devices[u.name]).ready;
            const state = loading ? t("unitLoadingUnknown") : m.stale && m.reportedAt ? t("lastKnown", { ago: ago(t, now - m.reportedAt) }) : m.units.length ? t(`state.${rowState}`) : t("notSharing");
            const jobs = rowState === "jobs" ? u.jobs : null;
            const label = u.name === m.name ? m.label : `${m.label} · ${names[i]}`;
            const here = rowState !== "offline"; // what was last heard of one that is not is old: nothing of now is said of it
            const held = here && running?.layerRanges && !u.commands ? running.layerRanges.filter((r) => r.device === u.name) : [];
            return (
              <div className={`machine hover-actions ${rowState}`} key={u.name}>
                <span className="kind"><Icon of={kindIcon(u.commands ? "cpu" : u.kind)} /></span>
                <div>
                  <div className="name">
                    {label}{" "}
                    {i === 0 && isDriver && view.maybeGone(m, now) ? <span className="actions"><button type="button" className="link small" aria-label={`${t("machine.remove")} ${m.label}`} onClick={() => setAsking(m.name)}>{t("machine.remove")}</button></span> : null}
                  </div>
                  {here && running?.warmth?.state === "warming" && running.warmth.devices[u.name] ? (
                    <div className="muted small">{unitLoadText(t, view.unitLoad(running.warmth.devices[u.name]))}</div>
                  ) : null}
                  {m.state === "yielded" && m.stopped
                    ? (u.name === units.find((x) => !x.commands)?.name ? <StoppedForMemory stopped={m.stopped} keepLess={m.own ? keepLess : undefined} adjust={m.own ? <a href="#/device?memory">{t("stopped.adjust")}</a> : null} /> : null)
                    : m.state === "yielded" && m.heldFor ? <div className="muted small">{t(`heldFor.${m.heldFor}`)}</div> : null}
                  {m.supplier ? <div className="muted small">{t("supplier.note")}</div> : null}
                  {u.commands && u.jobs?.queued && !["offline", "paused"].includes(rowState) ? <div className="muted small">{t("jobsQueued", { count: u.jobs.queued })}</div> : null}
                  {here && i === 0 && m.network ? (
                    <div className="muted small with-icon">
                      {LINK_ICONS[m.network.kind] ? <Icon of={LINK_ICONS[m.network.kind]} /> : null}
                      {t(`network.${m.network.kind}`)}{m.network.round_trip_ms != null ? ` · ${t("network.rtt", { ms: Math.round(m.network.round_trip_ms) })}` : ""}
                    </div>
                  ) : null}
                </div>
                <span className="small muted">{held.map((r) => t("layersHeld", { first: r.first, last: r.last })).join(t("listSep"))}</span>
                <span className="small right">{jobs?.usedBytes != null ? t("jobsUsing", { gib: view.gib(jobs.usedBytes) }) : u.commands && u.lentBytes != null ? t("roomNow", { gib: view.gib(u.lentBytes) }) : view.gib(u.lentBytes) ?? ""}</span>
                <span className={`small right state ${rowState}`}>{STATE_ICONS[rowState] ? <Icon of={STATE_ICONS[rowState]} /> : null}{state}</span>
              </div>
            );
          });
        })}
      </section>
      {asking ? (
        <Ask lines={[leaving > 1 ? t("machine.removeAskAll", { machine: labelOf(asking), n: leaving }) : t("machine.removeAsk", { machine: labelOf(asking) }), t("machine.removeMeans")]} yes={t("machine.remove")} careful
          onNo={() => setAsking(null)} onYes={() => { setAsking(null); void act(() => api.removeMachine(asking)); }} />
      ) : null}
      <section className="links">
        <a href="#/share">{t("share.link")}</a>
      </section>
    </main>
  );
}
