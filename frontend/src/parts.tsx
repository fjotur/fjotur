// Small pieces more than one screen uses.
import { useRef, useState } from "react";
import { Trans, useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import type { MemoryShort } from "./host";
import type { MachineView, ModelView, UnitLoad, WarmthView } from "./view";
import * as view from "./view";
import { Check, Copy, Icon, kindIcon } from "./icons";
import { updateGuide } from "./i18n";

// One cell per layer of the loaded model: filled where this device holds the layer, in the accent only while it works.
// One cell per layer of the model. `ends`, on the first strip of a list, names its first and last layer right on it.
export function Cells({ values, label, working = false, ends }: { values: boolean[]; label: string; working?: boolean; ends?: [string, string] }) {
  const cells = (
    <div className={working ? "cells working" : "cells"} role="img" aria-label={label} style={{ gridTemplateColumns: `repeat(${values.length}, minmax(0, 1fr))` }}>
      {values.map((on, i) => <span key={i} className={on ? "on" : ""} />)}
    </div>
  );
  if (!ends) return cells;
  return (
    <div className="cells-ends">
      <div className="layer-scale small muted" aria-hidden="true"><span>{ends[0]}</span><span>{ends[1]}</span></div>
      {cells}
    </div>
  );
}

export function CopyButton({ text, className = "small-button", icon = false }: { text: string; className?: string; icon?: boolean }) {
  const { t } = useTranslation();
  const [done, setDone] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setDone(true);
      setTimeout(() => setDone(false), 1500);
    } catch {
      setDone(false);
    }
  };
  return <button type="button" className={className} onClick={copy}>{icon ? <Icon of={done ? Check : Copy} /> : null}{done ? t("copied") : t("copy")}</button>;
}

export function ago(t: TFunction, seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return t("secondsAgo", { n: s });
  if (s < 3600) return t("minutesAgo", { n: Math.round(s / 60) });
  if (s < 48 * 3600) return t("hoursAgo", { n: Math.round(s / 3600) });
  return t("daysAgo", { n: Math.round(s / 86400) });
}

// Fjotur's mark: one block cut in two, the halves apart, one stitch across the cut holding them together.
export function Mark() {
  return (
    <svg className="brand-mark" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M3.5 6 L6 3.5 H16.5 L3.5 16.5 Z" fill="currentColor" stroke="currentColor" strokeWidth="1" strokeLinejoin="round" />
      <path d="M20.5 7.5 V18 L18 20.5 H7.5 Z" fill="currentColor" stroke="currentColor" strokeWidth="1" strokeLinejoin="round" />
      <path d="M10.2 10.2 L13.8 13.8" stroke="var(--accent)" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

// Whether a model is loaded, in one line: the overview, the models page and a chat waiting to start all say it the same way.
export function warmthText(t: TFunction, w: WarmthView | null): string | null {
  if (!w) return null;
  if (w.state === "warming") {
    if (w.progress == null) return t("warmth.warmingUnknown");
    return w.etaS != null ? t("warmth.warming", { pct: w.progress, eta: Math.max(1, Math.round(w.etaS)) }) : t("warmth.warmingNoEta", { pct: w.progress });
  }
  if (w.state === "cooling") return w.coldInS != null && w.coldInS >= 60 ? t("warmth.cooling", { n: Math.round(w.coldInS / 60) }) : t("warmth.coolingSoon");
  return t(`warmth.${w.state}`);
}

// Words that say a version differs, the part marked <update> being a link to how to update.
export function UpdateLinked({ line, values }: { line: string; values?: Record<string, unknown> }) {
  const { i18n } = useTranslation();
  return <Trans i18nKey={line} values={values} components={{ update: <a href={updateGuide(i18n.language)} target="_blank" rel="noopener" /> }} />;
}

// What would make a model fit: one machine lending more, or one more machine.
export function shortText(t: TFunction, short: NonNullable<ModelView["short"]>, labelOf: (name: string) => string): string {
  return short.machine ? t("m.lendMore", { machine: labelOf(short.machine), more: view.gib(short.bytes) }) : t("m.anotherMachine", { more: view.gib(short.bytes) });
}

// While a pool's first start measures its devices; minutes left only where the host can tell.
export function measuringText(t: TFunction, m: { etaS: number | null }): string {
  return m.etaS != null ? t("m.measuringEta", { n: Math.max(1, Math.round(m.etaS / 60)) }) : t("m.measuring");
}

// One device's line while its model loads.
export function unitLoadText(t: TFunction, load: UnitLoad): string {
  if (load.ready) return t("m.warm");
  return load.pct === null ? t("unitLoadingUnknown") : t("unitLoading", { pct: load.pct });
}

// The running model's layers, end to end, cut where one unit's run ends and the next one's begins: whose layers are
// where, at a glance. While the pool writes, a light runs through them in order, the way each token goes.
export function PoolStrip({ model, machines, thin = false }: { model: ModelView; machines: MachineView[]; thin?: boolean }) {
  const { t } = useTranslation();
  const runs = view.layerRuns(model.layers, model.layerRanges);
  const unitOf = (device: string | null) => {
    for (const m of machines) {
      const u = m.units.find((x) => x.name === device);
      if (u) return { m, u };
    }
    return null;
  };
  let tone = 0;
  return (
    <div className={thin ? "strip thin" : "strip"} role="img" aria-label={runs.map((r) => `${unitOf(r.device)?.m.label ?? "—"} ${r.first}–${r.last}`).join(", ")}>
      {runs.map((r) => {
        const found = unitOf(r.device);
        const working = !!found?.m.computing;
        const cls = r.device === null ? "run empty" : `run tone-${tone++ % 2}${working ? " working" : ""}`;
        const n = r.last - r.first + 1;
        return (
          <div className={cls} key={`${r.device}-${r.first}`} style={{ flexGrow: n }}>
            {!thin && found ? (
              <div className="run-head small">
                <Icon of={kindIcon(found.u.kind)} />
                <span>{found.m.units.length > 1 ? `${found.m.label} · ${found.u.hardware ?? t(`kind.${found.u.kind}`, { defaultValue: found.u.kind ?? "" })}` : found.m.label}</span>
              </div>
            ) : null}
            <div className="run-cells" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}>
              {Array.from({ length: n }, (_, i) => <span key={i} style={{ "--at": r.first - 1 + i, "--of": model.layers } as React.CSSProperties} />)}
            </div>
            {!thin ? <div className="run-foot small muted">{r.first === r.last ? r.first : `${r.first}–${r.last}`}</div> : null}
          </div>
        );
      })}
    </div>
  );
}

// How fast a download goes, from the readings this page has seen of it: kept per download, so another one starts afresh.
export function useDownloadPace(key: string, done: number | undefined, total: number | undefined) {
  const seen = useRef<{ key: string; list: view.PaceReading[] }>({ key, list: [] });
  if (seen.current.key !== key) seen.current = { key, list: [] };
  const list = seen.current.list;
  if (done != null && list[list.length - 1]?.done !== done) {
    const at = Date.now() / 1000;
    list.push({ at, done });
    while (list.length > 2 && list[0].at < at - 2 * view.PACE_WINDOW_S) list.shift();
  }
  return done != null && total ? view.downloadPace(list, total) : null;
}

export function paceText(t: TFunction, pace: { perSecond: number; leftS: number }): string {
  const rate = view.rate(pace.perSecond);
  if (pace.leftS < 60) return t("pace.soon", { rate });
  if (pace.leftS >= 90 * 60) return t("pace.hours", { rate, n: Math.round(pace.leftS / 3600) });
  return t("pace.min", { rate, n: Math.ceil(pace.leftS / 60) });
}

// Why memory is short now. The host says an amount to a tenth: one below that is still some, and never "0.0 GB".
export function memoryShortText(t: TFunction, s: MemoryShort): string {
  if (s.code === "pressure") return t(`memWhy.pressure.${s.level}`);
  if (s.code === "commit") return t("memWhy.commit", { gib: s.left_gib.toFixed(1) });
  const gib = Math.max(0.1, s.short_gib).toFixed(1);
  return s.code === "limit" ? t("memWhy.limit", { gib, limit: s.limit_gib.toFixed(1) }) : t("memWhy.below_keep", { gib });
}
