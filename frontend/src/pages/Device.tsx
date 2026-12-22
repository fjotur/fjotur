import { useState } from "react";
import { Icon, Pause, Play, kindIcon } from "../icons";
import { useTranslation } from "react-i18next";
import { useApi, useAct, useGiveName, usePoolView, useUsage } from "../data";
import type { MemoryShort, ShortOfMemory, YieldRules } from "../host";
import * as view from "../view";

const IDLE_CHOICES = [0, 1, 5, 15, 30, 60];
const SHORT_CHOICES: ShortOfMemory[] = ["by_busy", "stop_commands", "move_model"];
const DEFAULT_RULES: YieldRules = { full_screen: true, on_battery: true, input: false, away_minutes: 10 };

export function Device() {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  const { status, models, isDriver, labelOf } = usePoolView();
  const { usage } = useUsage();
  // How long an unused model stays loaded is the pool's, so it is set on the driver.
  const idleMinutes = Math.round((models.find((m) => m.warmth?.idleAfterS != null)?.warmth?.idleAfterS ?? 900) / 60);
  const rules = status?.yield || DEFAULT_RULES;
  const paused = Boolean(status?.paused);
  const heldFor = status?.yielding?.held ? status.yielding.for ?? null : null;
  const rows = view.lendRows(status);
  const lending = rows.some((r) => r.lentGib > 0) || Object.keys(status?.lent || {}).length > 0;
  // Amounts the person has moved but not applied yet; applying restarts this machine's sharing, so it waits for a click.
  const [draft, setDraft] = useState<Record<string, number>>({});
  const changed = Object.entries(draft).filter(([unit, gib]) => rows.find((r) => r.unit === unit)?.lentGib !== gib);
  const apply = async () => {
    const units = Object.fromEntries(changed.map(([unit, gib]) => [unit, { memory_gib: gib }]));
    if (await act(() => api.setLend(units))) setDraft({});
  };
  // A name to show this machine by: its own name stays underneath, for the pool and the record.
  const [naming, setNaming] = useState<string | null>(null);
  const [savingName, setSavingName] = useState(false);
  const giveName = useGiveName();
  const label = status ? labelOf(status.machine) : "";
  const saveName = async () => {
    if (!status || naming === null || savingName) return;
    if (naming.trim() === label) return setNaming(null);
    setSavingName(true);
    const kept = await act(() => api.rename(status.machine, naming.trim()));
    setSavingName(false);
    // The name as the host kept it (it may tidy what was typed), shown at once: the pool's copy says it a little later.
    if (kept !== null) {
      giveName(kept.machine, kept.display_name);
      setNaming(null);
    }
  };
  const toggle = (key: keyof YieldRules) => (e: React.ChangeEvent<HTMLInputElement>) => act(() => api.setYield({ [key]: e.target.checked }));
  const memory = rules.memory ?? null;
  // Model units moved to other devices for want of memory, and when each may come back.
  const aside = memory ? (Array.isArray(memory.stepped_aside) ? memory.stepped_aside.map((name) => [name, null] as const) : Object.entries(memory.stepped_aside).map(([name, s]) => [name, s.back_after_s] as const)) : [];
  const unitWord = (name: string) => {
    const row = rows.find((r) => r.unit === name || `${status?.machine}.${r.unit}` === name);
    return row ? t(`kind.${row.kind}`, { defaultValue: row.kind }) : name;
  };
  // A GiB amount typed in: empty is "none set" (the default, or no limit); anything else a number of 0 or more.
  const setAmount = (key: "keep_free_gib" | "lend_at_most_gib", text: string) => {
    const v = text.trim() === "" ? null : Number(text);
    if (v !== null && (!Number.isFinite(v) || v < 0)) return;
    if (v !== (memory?.[key] ?? null)) act(() => api.setYield({ [key]: v }));
  };
  const shortText = (s: MemoryShort) =>
    s.code === "pressure" ? t(`memWhy.pressure.${s.level}`) : s.code === "commit" ? t("memWhy.commit", { gib: s.left_gib.toFixed(1) }) 
      : s.code === "limit" ? t("memWhy.limit", { gib: s.short_gib.toFixed(1), limit: s.limit_gib.toFixed(1) }) : t("memWhy.below_keep", { gib: s.short_gib.toFixed(1) });
  const stateText = paused ? t("pausedNow") : heldFor ? t(`heldFor.${heldFor}`) : aside.length ? t("heldFor.memory") : lending ? t("sharing") : t("notSharing");
  return (
    <main className="page narrow">
      <section className="row spread">
        <div className="row">
          <span className={`kind ${paused ? "paused" : heldFor ? "yielded" : lending ? "computing" : "idle"}`} aria-hidden="true"><Icon of={kindIcon(rows[0]?.kind ?? null)} /></span>
          {naming === null ? (
            <span className="row hover-actions">
              <h1 title={label !== status?.machine ? status?.machine : undefined}>{label}</h1>
              {status ? <span className="actions"><button className="small-button" onClick={() => setNaming(label)}>{t("rename")}</button></span> : null}
            </span>
          ) : (
            <form className="row" onSubmit={(e) => { e.preventDefault(); void saveName(); }}>
              <input className="field" autoFocus maxLength={40} value={naming} aria-label={t("rename")} readOnly={savingName}
                onChange={(e) => setNaming(e.target.value)} onKeyDown={(e) => { if (e.key === "Escape") setNaming(null); }} />
              <button className="primary" type="submit" disabled={savingName}>{t("renameSave")}</button>
            </form>
          )}
          <span className="muted small">{stateText}</span>
        </div>
        <button className={paused ? "primary" : ""} aria-pressed={paused} onClick={() => act(() => (paused ? api.resume() : api.pause()))}><Icon of={paused ? Play : Pause} />{paused ? t("resume") : t("pause")}</button>
      </section>
      {rows.length ? (
        <section className="stack">
          <h2>{t("lendTitle")}</h2>
          {rows.map((r) => {
            const gib = draft[r.unit] ?? r.lentGib;
            return (
              <div className="lend" key={r.unit}>
                <label htmlFor={`lend-${r.unit}`}>
                  <span className="name">{t(`kind.${r.kind}`, { defaultValue: r.kind })}</span>
                  {r.model ? <span className="muted small"> · {view.shortModel(r.model)}</span> : null}
                </label>
                <input id={`lend-${r.unit}`} type="range" min={0} max={r.maxGib} step={1} value={gib}
                  onChange={(e) => setDraft({ ...draft, [r.unit]: Number(e.target.value) })} />
                <span className="small right">{gib ? `${gib} GB` : t("lendNone")}</span>
              </div>
            );
          })}
          {changed.length ? (
            <div className="row">
              <button className="primary" onClick={apply}>{t("apply")}</button>
              <span className="muted small">{t("lendRestarts")}</span>
            </div>
          ) : null}
        </section>
      ) : null}
      <section className="stack">
        <h2>{t("yieldTitle")}</h2>
        <label className="check"><input type="checkbox" checked={rules.full_screen} onChange={toggle("full_screen")} />{t("fullscreen")}</label>
        <label className="check"><input type="checkbox" checked={rules.on_battery} onChange={toggle("on_battery")} />{t("battery")}</label>
        <label className="check"><input type="checkbox" checked={rules.input} onChange={toggle("input")} />{t("activity2")}</label>
      </section>
      {memory ? (
        <section className="stack">
          <h2>{t("memoryTitle")}</h2>
          <label className="lend">
            <span className="name">{t("keepFree")}</span>
            <input className="field" type="number" min={0} max={memory.total_gib} step={1} inputMode="decimal"
              key={`keep-${memory.keep_free_gib}`} defaultValue={memory.keep_free_gib ?? ""} placeholder={`${memory.keep_free_default_gib}`}
              onBlur={(e) => setAmount("keep_free_gib", e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }} />
            <span className="small right">GB</span>
          </label>
          <label className="lend">
            <span className="name">{t("lendAtMost")}</span>
            <input className="field" type="number" min={0} max={memory.total_gib} step={1} inputMode="decimal"
              key={`most-${memory.lend_at_most_gib}`} defaultValue={memory.lend_at_most_gib ?? ""} placeholder={t("noLimit")}
              onBlur={(e) => setAmount("lend_at_most_gib", e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }} />
            <span className="small right">GB</span>
          </label>
          <label className="lend">
            <span className="name">{t("shortTitle")}</span>
            <select className="field" value={memory.short_of_memory} onChange={(e) => act(() => api.setYield({ short_of_memory: e.target.value as ShortOfMemory }))}>
              {SHORT_CHOICES.map((c) => <option key={c} value={c}>{t(`short.${c}`)}</option>)}
            </select>
            <span />
          </label>
          <span className="muted small" aria-live="polite">
            {memory.available_gib != null ? t("memNow", { free: Math.round(memory.available_gib), room: Math.round(memory.room_gib ?? 0) }) : null}
            {memory.short ? <> · {shortText(memory.short)}</> : !memory.taking_jobs ? <> · {t("memShort")}</> : null}
          </span>
          {aside.map(([name, back]) => (
            <span className="muted small" key={name}>{back ? t("memAside", { unit: unitWord(name), m: Math.max(1, Math.ceil(back / 60)) }) : t("memAsideNow", { unit: unitWord(name) })}</span>
          ))}
        </section>
      ) : null}
      {isDriver ? (
        <section className="stack">
          <h2>{t("idleTitle")}</h2>
          <label className="row">
            <span className="sr">{t("idleTitle")}</span>
            <select className="field" value={IDLE_CHOICES.includes(idleMinutes) ? idleMinutes : 15} onChange={(e) => act(() => api.setIdle(Number(e.target.value)))}>
              {IDLE_CHOICES.map((n) => <option key={n} value={n}>{n === 0 ? t("idleNow") : t("minutes", { n })}</option>)}
            </select>
          </label>
        </section>
      ) : null}
      {usage ? (
        <section className="stack">
          <h2>{t("usage.title")}</h2>
          <a href="#/usage">{t(usage.choice === "share" ? "usage.nowSharing" : "usage.nowNot")}</a>
        </section>
      ) : null}
      <section>
        <button className="link" onClick={() => { if (window.confirm(t("leaveConfirm"))) act(() => api.leave(false)); }}>{t("leave")}</button>
      </section>
    </main>
  );
}
