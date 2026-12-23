import { useEffect, useRef, useState, type DragEvent, type KeyboardEvent } from "react";
import { useTranslation } from "react-i18next";
import { useApi, useAct, useNotice, usePoolView } from "../data";
import { useArrangement } from "../arrangement";
import * as view from "../view";
import { plain } from "../i18n";
import { UpdateLinked, measuringText, paceText, shortText, useDownloadPace } from "../parts";
import { Download, FolderPlus, GripVertical, Icon, MODEL_ICONS, Pencil, Play, RotateCcw, Trash2, X } from "../icons";

// A handle is a focusable element, not a <button>: Firefox starts no drag from a button.
// What is being dragged: a model or a group, by its name or id. Only the kind can be read while it is over a target.
const MODEL_DRAG = "application/x-fjotur-model";
const GROUP_DRAG = "application/x-fjotur-group";
// Where a drop would go now: before the model at `index` in a group (its length: at the end), or before a group.
type Over = { group: string; index: number } | { before: string } | null;

export function Models() {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  const { setNotice } = useNotice();
  const { machines, models, lent, labelOf } = usePoolView();
  const [kept, keep] = useArrangement();
  const groups = view.arrange(models, kept);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [over, setOver] = useState<Over>(null);
  const [said, setSaid] = useState("");
  // A row moved by the keyboard is drawn anew in its new place: its handle takes the focus back there.
  const handles = useRef(new Map<string, HTMLDivElement>());
  const [refocus, setRefocus] = useState<string | null>(null);
  useEffect(() => {
    if (!refocus) return;
    handles.current.get(refocus)?.focus();
    setRefocus(null); // once: a later change elsewhere (a group being named) keeps its own focus
  }, [refocus, kept]);

  // Every change starts from the groups as drawn, so the first one keeps the families as they stood.
  const change = (to: (a: view.Arrangement) => view.Arrangement) => keep(to(view.arrangement(groups)));
  const moveModelTo = (name: string, group: string, index: number) => change((a) => view.moveModel(a, name, group, index));
  const moveGroupTo = (id: string, index: number) => change((a) => view.moveGroup(a, id, index));

  // Up and down on a model's handle: one place, and past a group's end into the next group.
  const modelKey = (e: KeyboardEvent, name: string, gi: number, i: number) => {
    const g = groups[gi];
    const up = e.key === "ArrowUp", down = e.key === "ArrowDown";
    if (!up && !down) return;
    e.preventDefault();
    let to: { group: view.ModelGroup<view.ModelView>; index: number; at: number } | null = null;
    if (up && i > 0) to = { group: g, index: i - 1, at: i - 1 };
    else if (up && gi > 0) to = { group: groups[gi - 1], index: groups[gi - 1].models.length, at: groups[gi - 1].models.length };
    else if (down && i < g.models.length - 1) to = { group: g, index: i + 2, at: i + 1 };
    else if (down && gi < groups.length - 1) to = { group: groups[gi + 1], index: 0, at: 0 };
    if (!to) return;
    moveModelTo(name, to.group.id, to.index);
    setRefocus(`model:${name}`);
    setSaid(t("arrange.movedModel", { model: view.shortName(name), group: to.group.label, at: to.at + 1 }));
  };
  const groupKey = (e: KeyboardEvent, id: string, gi: number) => {
    const to = e.key === "ArrowUp" ? gi - 1 : e.key === "ArrowDown" ? gi + 1 : null;
    if (to == null) return;
    e.preventDefault();
    if (to < 0 || to >= groups.length) return;
    moveGroupTo(id, to);
    setRefocus(`group:${id}`);
    setSaid(t("arrange.movedGroup", { group: groups[gi].label, at: to + 1 }));
  };

  const dragKind = (e: DragEvent) => (e.dataTransfer.types.includes(MODEL_DRAG) ? "model" : e.dataTransfer.types.includes(GROUP_DRAG) ? "group" : null);
  const dragOver = (e: DragEvent, there: Over) => {
    if (!there) return;
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = "move";
    if (JSON.stringify(there) !== JSON.stringify(over)) setOver(there);
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const model = e.dataTransfer.getData(MODEL_DRAG), group = e.dataTransfer.getData(GROUP_DRAG);
    if (model && over && "group" in over) moveModelTo(model, over.group, over.index);
    if (group && over && "before" in over) moveGroupTo(group, Math.max(0, groups.findIndex((g) => g.id === over.before) - (groups.findIndex((g) => g.id === group) < groups.findIndex((g) => g.id === over.before) ? 1 : 0)));
    setOver(null);
  };
  // Over a model's row a model goes before it, a group before the row's group; over a group's heading or the room
  // below its last row, a model goes first or last in it.
  const overRow = (e: DragEvent, group: string, index: number) => dragOver(e, dragKind(e) === "model" ? { group, index } : dragKind(e) === "group" ? { before: group } : null);
  const overGroup = (e: DragEvent, group: string, index: number) => dragOver(e, dragKind(e) === "model" ? { group, index } : dragKind(e) === "group" ? { before: group } : null);

  const addGroup = () => {
    const id = `group:${crypto.randomUUID()}`;
    change((a) => view.addGroup(a, id, t("arrange.newName")));
    setRenaming(id);
  };
  const rename = (id: string, name: string) => {
    change((a) => view.renameGroup(a, id, name));
    setRenaming(null);
  };
  const backToFamilies = () => {
    if (window.confirm(t("arrange.resetConfirm"))) keep(null);
  };

  // A tool connected before keeps the length it was written with, so a change says to write it again.
  const chooseContext = async (name: string, tokens: number) => {
    if (await act(() => api.setContext(name, tokens))) setNotice({ key: "ctx.reconnect" });
  };
  const own = machines.find((m) => m.own);
  // One device of a machine that has several, by its machine and its hardware.
  const unitOf = (machine: string, unit: string) => {
    const units = machines.find((m) => m.name === machine)?.units ?? [];
    const label = view.unitLabels(units, (kind) => t(`kind.${kind}`, { defaultValue: kind }))[units.findIndex((u) => u.name === unit)];
    return label ? t("unitOnMachine", { machine: labelOf(machine), unit: label }) : labelOf(machine);
  };
  const switching = models.some((m) => m.switching?.state === "loading");
  // The pool answers nothing while the other model loads, so it is asked about first.
  const run = async (name: string) => {
    const was = models.find((m) => m.running);
    if (was && !window.confirm(t("serve.confirm", { model: view.shortName(name), was: view.shortName(was.name) }))) return;
    if (await act(() => api.serveModel(name), (e) => view.serveRefused(e.code, e.data, name))) setNotice({ key: "ctx.reconnect" });
  };
  const singleMax = machines.reduce((n, m) => Math.max(n, m.lentBytes || 0), 0) || null;
  // What fits is weighed against what is lent now: a machine closed outside its hours or in its owner's use lends nothing.
  // Null where the pool does not say who is in it now: then no share and no colour is made up.
  const fits = new Map(models.map((m) => [m.name, view.memoryFit(m, lent)]));
  // A bar is drawn against what is lent, as its share is: a model that does not fit fills it.
  const scale = lent || Math.max(...[...fits.values()].map((f) => f.bytes || 0)) || 1;
  return (
    <main className="page models" onDragEnd={() => setOver(null)}>
      <section className="row spread hover-actions models-head">
        <h1>{t("modelsTitle")}</h1>
        <div className="row">
          <div className="actions">
            {kept ? <button className="small-button" onClick={backToFamilies}><Icon of={RotateCcw} />{t("arrange.reset")}</button> : null}
            <button className="small-button" onClick={addGroup}><Icon of={FolderPlus} />{t("arrange.add")}</button>
          </div>
          <span className="muted small">{lent !== 0 ? t("capacity", { lent: view.gib(lent) ?? "—", disk: view.gib(own?.diskFree) ?? "—" }) : t("capacityNone", { disk: view.gib(own?.diskFree) ?? "—" })}</span>
        </div>
      </section>
      <p className="sr" aria-live="polite">{said}</p>
      {groups.map((g, gi) => (
        <section key={g.id} className={`model-group${over && "before" in over && over.before === g.id ? " drop-before" : ""}`} aria-labelledby={`group-${gi}`}
          onDragOver={(e) => overGroup(e, g.id, g.models.length)} onDrop={drop}>
          <div className="group-head hover-actions" onDragOver={(e) => overGroup(e, g.id, 0)} onDrop={drop}>
            <div className="handle" role="button" tabIndex={0} draggable aria-label={t("arrange.moveGroup", { group: g.label })} title={t("arrange.handle")}
              ref={(el) => void (el ? handles.current.set(`group:${g.id}`, el) : handles.current.delete(`group:${g.id}`))}
              onDragStart={(e) => { e.dataTransfer.setData(GROUP_DRAG, g.id); e.dataTransfer.effectAllowed = "move"; }}
              onKeyDown={(e) => groupKey(e, g.id, gi)}><Icon of={GripVertical} /></div>
            {renaming === g.id ? (
              <input className="group-name" autoFocus defaultValue={g.label} aria-label={t("arrange.name")} id={`group-${gi}`}
                onFocus={(e) => e.currentTarget.select()}
                onBlur={(e) => rename(g.id, e.currentTarget.value)}
                onKeyDown={(e) => { if (view.composing(e.nativeEvent)) return; if (e.key === "Enter") e.currentTarget.blur(); if (e.key === "Escape") setRenaming(null); }} />
            ) : <h2 className="group-name" id={`group-${gi}`}>{g.label}</h2>}
            <div className="actions">
              <button className="small-button" onClick={() => setRenaming(g.id)}><Icon of={Pencil} />{t("arrange.rename")}</button>
              {g.family ? null : <button className="small-button" onClick={() => change((a) => view.removeGroup(a, g.id))}><Icon of={X} />{t("arrange.remove")}</button>}
            </div>
          </div>
          <div className="list">
            {g.models.map((m, i) => (
              <ModelRow key={m.name} m={m} fit={fits.get(m.name)!} scale={scale} singleMax={singleMax}
                dropBefore={over != null && "group" in over && over.group === g.id && over.index === i}
                handle={(el) => void (el ? handles.current.set(`model:${m.name}`, el) : handles.current.delete(`model:${m.name}`))}
                onDragOver={(e) => overRow(e, g.id, i)} onDrop={drop} onKey={(e) => modelKey(e, m.name, gi, i)}
                own={own?.name ?? null} switching={switching} labelOf={labelOf} unitOf={unitOf} chooseContext={chooseContext} run={run} />
            ))}
            {over && "group" in over && over.group === g.id && over.index === g.models.length ? <div className="drop-line" /> : null}
          </div>
        </section>
      ))}
    </main>
  );
}

function ModelRow({ m, fit, scale, singleMax, dropBefore, handle, onDragOver, onDrop, onKey, own, switching, labelOf, unitOf, chooseContext, run }: {
  m: view.ModelView; fit: view.MemoryFit; scale: number; singleMax: number | null; dropBefore: boolean;
  handle: (el: HTMLDivElement | null) => void; onDragOver: (e: DragEvent) => void; onDrop: (e: DragEvent) => void; onKey: (e: KeyboardEvent) => void;
  own: string | null; switching: boolean; labelOf: (name: string) => string; unitOf: (machine: string, unit: string) => string;
  chooseContext: (name: string, tokens: number) => void; run: (name: string) => void;
}) {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  // Only what the pool serves can differ, so this comes before its running: here the machine takes no part in it.
  // Until devices report how far they have loaded, loading has no percentage to show.
  const unplaced = view.unplacedLine(m);
  const state = m.different ? plain(t("m.different"))
    : m.measuring ? measuringText(t, m.measuring)
    : m.running ? (m.warmth ? (m.warmth.state === "warming" && m.warmth.progress == null ? t("unitLoadingUnknown") : t(`m.${m.warmth.state}`, { pct: m.warmth.progress ?? 0 })) : t("m.running"))
    : m.switching?.state === "loading" ? t("serve.loading")
    : m.downloading ? t("m.downloading", { pct: m.downloading.pct ?? 0 })
    : m.failed ? (m.failed.noRoom ? t("m.noRoom", { missing: view.gib(m.failed.missingBytes) }) : t("m.failed"))
    : m.switching?.state === "went_back" ? t("serve.wentBack", { model: view.shortName(m.switching.to) })
    : m.short ? shortText(t, m.short, labelOf)
    : unplaced ? t(unplaced.key)
    : m.ready.length ? t("m.ready") : t("m.unknown");
  // On a member the buttons stay: pressing one says which machine the change is made on.
  const canChange = !m.downloading;
  const drawn = m.running ? MODEL_ICONS.running : m.downloading ? MODEL_ICONS.downloading : m.failed ? MODEL_ICONS.failed : m.ready.length ? MODEL_ICONS.ready : MODEL_ICONS.missing;
  // The figure says what the colour says, for whoever cannot tell the colours apart: how much, and how much of the pool.
  const need = fit.bytes == null ? null : t(fit.atLeast ? "fit.atLeast" : "fit.need", { size: view.gib(fit.bytes) });
  const share = fit.share == null ? null : t("fit.share", { pct: Math.round(fit.share * 100) });
  const back = !m.different && !m.measuring && !m.running && !m.downloading && !m.failed && m.switching?.state === "went_back" ? m.switching.reason : null;
  const why = m.failed && !m.failed.noRoom && !m.different && !m.running && !m.measuring && !m.downloading && !m.switching ? m.failed.error
    : unplaced?.words && !m.different && !m.downloading && !m.failed && !m.switching ? unplaced.words
    : !back ? null
    : back.kind === "lend" ? t("m.lendMore", { machine: back.unit ? unitOf(back.machine, back.unit) : labelOf(back.machine), more: view.gib(back.bytes) })
    : back.kind === "machine" ? t("m.anotherMachine", { more: view.gib(back.bytes) })
    : back.kind === "code" ? t(`serve.why.${back.code}`) : back.words;
  const keptText = (kept: number | null) => {
    const line = view.keptLine(kept);
    return line && t(line.key, line.vars ?? {});
  };
  return (
    <div className={`model hover-actions${m.running ? " running" : m.ready.length ? "" : " absent"}${dropBefore ? " drop-before" : ""}`} onDragOver={onDragOver} onDrop={onDrop}>
      <div className="handle" role="button" tabIndex={0} draggable ref={handle} aria-label={t("arrange.moveModel", { model: view.shortName(m.name) })} title={t("arrange.handle")}
        onDragStart={(e) => { e.dataTransfer.setData(MODEL_DRAG, m.name); e.dataTransfer.effectAllowed = "move"; }} onKeyDown={onKey}><Icon of={GripVertical} /></div>
      <span className="kind" aria-hidden="true"><Icon of={drawn} /></span>
      <div>
        <div className="name">{view.shortName(m.name)}</div>
        <div className="muted small fit-line">
          {need ? <span className="fit" title={t(`fit.${fit.tone}`)}><i className={`fit-dot ${fit.tone}`} aria-hidden="true" /><span className="sr">{t(`fit.${fit.tone}`)}</span>{[need, share].filter(Boolean).join(" · ")}</span> : null}
          {m.running && !(m.context && m.contexts.length) && keptText(m.kept) ? <span>{keptText(m.kept)}</span> : null}
        </div>
        {m.running && m.context && m.contexts.length ? (
          <select className="small-select" aria-label={t("ctx.label")} value={m.context} onChange={(e) => chooseContext(m.name, Number(e.target.value))}>
            {m.contexts.some((c) => c.tokens === m.context) ? null : <option value={m.context}>{view.contextLabel(m.context)}</option>}
            {m.contexts.map((c) => (
              <option key={c.tokens} value={c.tokens} disabled={!c.fits} title={c.why ?? undefined}>
                {c.fits ? [c.seats ? t("ctx.seats", { size: view.contextLabel(c.tokens), seats: c.seats }) : view.contextLabel(c.tokens), keptText(c.kept)].filter(Boolean).join(" · ")
                  : c.fileMost ? t("ctx.fileMost", { size: view.contextLabel(c.tokens), most: view.contextLabel(c.fileMost) })
                  : c.short ? t("ctx.short", { size: view.contextLabel(c.tokens), more: view.gib(c.short.bytes) })
                  : t("ctx.noFit", { size: view.contextLabel(c.tokens) })}
              </option>
            ))}
          </select>
        ) : null}
      </div>
      <div className="bar" role="img" aria-label={state}>
        <span className={`fill ${fit.tone}`} style={{ width: `${Math.min(100, ((fit.bytes || 0) / scale) * 100)}%` }} />
        {singleMax ? <span className="mark" style={{ left: `${Math.min(100, (singleMax / scale) * 100)}%` }} /> : null}
      </div>
      {m.downloading && !m.different ? <Downloading name={m.name} at={m.downloading} text={state} /> : <span className={`small ${m.running && !m.different ? "key-text" : "muted"}`}>{m.different ? <UpdateLinked line="m.different" /> : state}</span>}
      {why ? <div className="why small muted">{why}{back?.kind === "code" && back.words ? <div lang="en">{back.words}</div> : null}</div> : null}
      <div className="actions">
        {canChange ? (own && m.ready.includes(own)
          ? <button className="small-button" onClick={() => act(() => api.removeModel(m.name))}><Icon of={Trash2} />{t("remove")}</button>
          : m.different ? null : <button className={`small-button${m.ready.length ? "" : " primary"}`} onClick={() => act(() => api.downloadModel(m.name))}><Icon of={Download} />{t("download")}</button>) : null}
        {canChange && m.ready.length && !m.running && !m.measuring && !m.onlyServed
          ? <button className="small-button shown" disabled={switching} onClick={() => run(m.name)}><Icon of={Play} />{t("serve.run")}</button> : null}
      </div>
    </div>
  );
}

// A download in progress: how far, and once two readings say it, how fast and how long the rest takes.
function Downloading({ name, at, text }: { name: string; at: { machine: string; doneBytes?: number; totalBytes?: number }; text: string }) {
  const { t } = useTranslation();
  const pace = useDownloadPace(`${at.machine}/${name}`, at.doneBytes, at.totalBytes);
  return <span className="small muted stack-tight"><span>{text}</span>{pace ? <span>{paceText(t, pace)}</span> : null}</span>;
}
