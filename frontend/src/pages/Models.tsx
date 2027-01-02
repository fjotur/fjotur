import { useEffect, useRef, useState, type DragEvent, type KeyboardEvent } from "react";
import { useTranslation } from "react-i18next";
import { ApiError } from "../api";
import { useApi, useAct, useNotice, usePoolView } from "../data";
import { useArrangement } from "../arrangement";
import * as view from "../view";
import { plain } from "../i18n";
import { Ask, UpdateLinked, diskText, measuringText, paceText, shortText, stoppedWords, useDownloadPace } from "../parts";
import { Download, FolderPlus, GripVertical, Icon, MODEL_ICONS, Pencil, Play, RotateCcw, Trash2, X } from "../icons";

// A handle is a focusable element, not a <button>: Firefox starts no drag from a button.
// What is being dragged: a model or a group, by its name or id. Only the kind can be read while it is over a target.
const MODEL_DRAG = "application/x-fjotur-model";
const GROUP_DRAG = "application/x-fjotur-group";
// Where a drop would go now: before the model at `index` in a group (its length: at the end), or before a group (null: after the last).
type Over = { group: string; index: number } | { before: string | null } | null;

export function Models() {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  const { setNotice } = useNotice();
  const { machines, models, lent, lentMost, driver, labelOf } = usePoolView();
  const [kept, keep] = useArrangement();
  const groups = view.arrange(models, kept);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [over, setOver] = useState<Over>(null);
  const [said, setSaid] = useState("");
  const [asking, setAsking] = useState<{ name: string; lacksGib: number } | null>(null); // to run one that may be stopped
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
    if (group && over && "before" in over) change((a) => view.dropGroup(a, group, over.before));
    setOver(null);
  };
  // A group goes before the one it is over from its upper half, and after it from its lower.
  const byHalf = (e: DragEvent, group: string): Over => {
    const box = (e.currentTarget as Element).closest(".model-group")!.getBoundingClientRect();
    const gi = groups.findIndex((g) => g.id === group);
    return { before: e.clientY < box.top + box.height / 2 ? group : groups[gi + 1]?.id ?? null };
  };
  // Over a model's row a model goes before it; over a group's heading or the room
  // below its last row, a model goes first or last in it.
  const overRow = (e: DragEvent, group: string, index: number) => dragOver(e, dragKind(e) === "model" ? { group, index } : dragKind(e) === "group" ? byHalf(e, group) : null);
  const overGroup = (e: DragEvent, group: string, index: number) => dragOver(e, dragKind(e) === "model" ? { group, index } : dragKind(e) === "group" ? byHalf(e, group) : null);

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
  const loading = models.map((m) => m.switching).find((s) => s?.state === "loading");
  const switchingFrom = loading?.state === "loading" ? loading.from : null;
  // The pool answers nothing while the other model loads, so it is asked about first.
  const run = async (name: string) => {
    const was = models.find((m) => m.running);
    const m = models.find((x) => x.name === name);
    // Back to the one before, while the other loads or waits for memory: the host always takes it.
    if (name === switchingFrom) return serve(name, false);
    if (m && view.mayStop(m, lent)) return setAsking({ name, lacksGib: m.lacksFreeGib! });
    const stopped = was ?? models.find((x) => x.served && x.retired);
    if (stopped && !window.confirm([t("serve.confirm", { model: view.shortName(name), was: view.shortName(stopped.name) }), ...leaving(name)].join("\n\n"))) return;
    await serve(name, false);
  };
  // A retired model cannot be chosen again once the pool has left it, so that is said first, running or not.
  const leaving = (name: string) => models.filter((m) => m.served && m.retired && m.name !== name).map((m) => t("serve.confirmRetired", { was: view.shortName(m.name) }));
  const serve = async (name: string, anyway: boolean) => {
    // Less may be free by now than when the page last heard: the host says so, and it is asked about then.
    let lacksGib: number | null = null;
    const done = await act(() => api.serveModel(name, anyway).catch((e) => {
      if (anyway || !(e instanceof ApiError) || e.data.can_anyway !== true) throw e;
      lacksGib = Number(e.data.short_gib);
      return null;
    }), (e) => view.serveRefused(e.code, e.data, name));
    if (lacksGib !== null) setAsking({ name, lacksGib });
    else if (done) setNotice({ key: "ctx.reconnect" });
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
      {asking ? (
        <Ask lines={[t("serve.mayStop", { gib: asking.lacksGib.toFixed(1) }), ...leaving(asking.name)]} yes={t("serve.anyway")} careful
          onNo={() => setAsking(null)} onYes={() => { setAsking(null); void serve(asking.name, true); }} />
      ) : null}
      {groups.map((g, gi) => (
        <section key={g.id} className={`model-group${over && "before" in over && over.before === g.id ? " drop-before" : ""}${over && "before" in over && over.before === null && gi === groups.length - 1 ? " drop-after" : ""}`} aria-labelledby={`group-${gi}`}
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
              {g.family && g.models.length ? null : <button className="small-button" onClick={() => change((a) => view.removeGroup(a, g.id))}><Icon of={X} />{t("arrange.remove")}</button>}
            </div>
          </div>
          <div className="list">
            {g.models.map((m, i) => (
              <ModelRow key={m.name} m={m} fit={fits.get(m.name)!} lacksGib={view.lacksToRun(m, lent)} from={view.fitsFrom(m, fits.get(m.name)!, lentMost, Date.now() / 1000)} scale={scale} singleMax={singleMax}
                dropBefore={over != null && "group" in over && over.group === g.id && over.index === i}
                handle={(el) => void (el ? handles.current.set(`model:${m.name}`, el) : handles.current.delete(`model:${m.name}`))}
                onDragOver={(e) => overRow(e, g.id, i)} onDrop={drop} onKey={(e) => modelKey(e, m.name, gi, i)}
                own={own?.name ?? null} goesTo={view.downloadsTo(m, machines, driver)} machines={machines} driver={driver} switchingFrom={switchingFrom} labelOf={labelOf} unitOf={unitOf} chooseContext={chooseContext} chooseSeats={(name, seats) => void act(() => api.setSeats(name, seats), (e) => (e.code === "does_not_fit" ? { key: "seats.refused", vars: { seats } } : null))} run={run} retiredStep={view.retiredStep(m, models)} />
            ))}
            {over && "group" in over && over.group === g.id && over.index === g.models.length ? <div className="drop-line" /> : null}
          </div>
        </section>
      ))}
    </main>
  );
}

const ASKED_FROM = 2 ** 30; // as much of a download is not thrown away without asking
const AUTO = "auto"; // no number of its owner's: the pool finds it

function ModelRow({ m, fit, lacksGib, from, scale, singleMax, dropBefore, handle, onDragOver, onDrop, onKey, own, switchingFrom, labelOf, unitOf, chooseContext, chooseSeats, run, retiredStep, goesTo, machines, driver }: {
  m: view.ModelView; fit: view.MemoryFit; lacksGib: number | null; from: number | null; scale: number; singleMax: number | null; dropBefore: boolean;
  handle: (el: HTMLDivElement | null) => void; onDragOver: (e: DragEvent) => void; onDrop: (e: DragEvent) => void; onKey: (e: KeyboardEvent) => void;
  own: string | null; switchingFrom: string | null; labelOf: (name: string) => string; unitOf: (machine: string, unit: string) => string;
  chooseContext: (name: string, tokens: number) => void; chooseSeats: (name: string, seats: number | null) => void; run: (name: string) => void; retiredStep: "switch" | "download" | null; goesTo: string[]; machines: view.MachineView[]; driver: string | null;
}) {
  const { t, i18n } = useTranslation();
  const api = useApi();
  const act = useAct();
  // On a member the buttons stay: pressing one says which machine the change is made on.
  // Nor is there anything to download where the file is on a disk not connected: the host waits for the disk.
  const canChange = !m.downloading && !m.failed?.disconnected;
  // A download that failed is tried again by itself: it is called off, not asked for once more.
  const ends = !m.served && (m.downloading !== null || (m.failed !== null && m.wanted));
  // It is run by the driver, which reads its texts and gives it out: one that only another machine has is downloaded first.
  const here = machines.some((mc) => mc.name === driver) ? m.ready.includes(driver!) : m.ready.length > 0;
  const canDownload = canChange && !ends && !here && !m.different && !(m.retired && !m.served);
  const [asks, setAsks] = useState<"files" | "cancel" | null>(null);
  const files = view.filesOf(m.name, machines);
  const gone = view.removalOf(m.name, machines, Date.now() / 1000);
  // Not of one that runs, or that the pool is on its way to or from.
  const canDelete = canChange && files.on.length > 0 && !m.served && !m.measuring && m.switching?.state !== "loading" && switchingFrom !== m.name && !gone?.going.length;
  const names = (list: string[]) => list.map(labelOf).join(t("listSep"));
  const askLines = asks === "files" ? [t("files.ask", { model: view.shortName(m.name) }), ...files.on.map((f) => t("files.frees", { machine: labelOf(f.machine), size: view.gib(f.bytes) })),
    ...(files.away.length ? [t("files.away", { machines: names(files.away) })] : []), ...(files.older.length ? [t("files.older", { machines: names(files.older) })] : []),
    ...(files.ownFolder.length ? [t("files.ownFolder", { machines: names(files.ownFolder) })] : []), ...(m.fileBytes ? [t("files.again", { size: view.gib(m.fileBytes) })] : [])]
    : [t("cancelLoses", { size: view.gib(m.downloadedBytes) })];
  const goneLines = gone ? [gone.going.length ? t("files.going", { machines: names(gone.going) }) : null, gone.freed ? t("files.freed", { size: view.gib(gone.freed) }) : null,
    ...gone.not.map((n) => t(`files.not.${n.why}`, { machine: labelOf(n.machine), words: n.words }))].filter((l) => l !== null) : [];
  const remove = () => act(() => api.removeModel(m.name), (e) => view.serveRefused(e.code, e.data, m.name));
  // Only what the pool serves can differ, so this comes before its running: here the machine takes no part in it.
  // Until devices report how far they have loaded, loading has no percentage to show.
  const unplaced = view.unplacedLine(m);
  const waits = !m.different && !m.measuring && !m.running && m.switching?.state === "loading" && m.switching.waits ? stoppedWords(t, i18n.language, m.switching.waits) : null;
  const state = m.different ? plain(t("m.different"))
    : m.measuring ? measuringText(t, m.measuring)
    : m.running ? (m.warmth ? (m.warmth.state === "warming" && m.warmth.progress == null ? t("unitLoadingUnknown") : t(`m.${m.warmth.state}`, { pct: m.warmth.progress ?? 0 })) : t("m.running"))
    : m.switching?.state === "loading" ? (waits?.join(" · ") ?? t("serve.loading"))
    : m.downloading ? t("m.downloading", { pct: m.downloading.pct ?? 0 })
    : m.failed ? (m.failed.noRoom ? t("m.noRoom", { missing: view.gib(m.failed.missingBytes) }) : m.failed.disconnected ? diskText(t, m.failed.machine === own ? null : labelOf(m.failed.machine)) : t("m.failed"))
    : m.switching?.state === "went_back" ? t("serve.wentBack", { model: view.shortName(m.switching.to) })
    : lacksGib ? t("stopped.lacks", { gib: lacksGib.toFixed(1) })
    : m.short ? shortText(t, m.short, labelOf)
    : unplaced ? t(unplaced.key)
    : here ? t("m.ready") : t("m.unknown");
  // Which machines a download goes to is said as its button is: with the mouse or the keyboard on the row, and always under a finger.
  const goes = canDownload && !m.failed && !m.served && goesTo.some((name) => name !== own) ? t("m.goesTo", { machines: goesTo.map(labelOf).join(t("listSep")) }) : null;
  const drawn = m.running ? MODEL_ICONS.running : m.downloading ? MODEL_ICONS.downloading : m.failed ? MODEL_ICONS.failed : here ? MODEL_ICONS.ready : MODEL_ICONS.missing;
  // The figure says what the colour says, for whoever cannot tell the colours apart: how much, and how much of the pool.
  const need = fit.bytes == null ? null : t(fit.atLeast ? "fit.atLeast" : "fit.need", { size: view.gib(fit.bytes) });
  // Short of memory now, not later in the day.
  const later = from == null || m.running ? null : new Date(from * 1000).toLocaleTimeString(i18n.language, { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
  const share = fit.share == null ? null : t("fit.share", { pct: Math.round(fit.share * 100) });
  const back = !m.different && !m.measuring && !m.running && !m.downloading && !m.failed && m.switching?.state === "went_back" ? m.switching.reason : null;
  const why = m.failed && !m.failed.noRoom && !m.failed.disconnected && !m.different && !m.running && !m.measuring && !m.downloading && !m.switching ? m.failed.error
    : unplaced?.words && !m.different && !m.downloading && !m.failed && !m.switching ? unplaced.words
    : !back ? null
    : back.kind === "lend" ? t("m.lendMore", { machine: back.unit ? unitOf(back.machine, back.unit) : labelOf(back.machine), more: view.gib(back.bytes) })
    : back.kind === "machine" ? t("m.anotherMachine", { more: view.gib(back.bytes) })
    : back.kind === "code" ? t(`serve.why.${back.code}`) : back.words;
  const keptText = (kept: number | null) => {
    const line = view.keptLine(kept);
    return line && t(line.key, line.vars ?? {});
  };
  const { less, rereads } = m;
  const at = (seconds: number) => new Intl.DateTimeFormat(i18n.language, { hour: "2-digit", minute: "2-digit", hourCycle: "h23" }).format(seconds * 1000);
  const units = new Intl.ListFormat(i18n.language, { type: "conjunction" }).format(less?.away.map((u) => unitOf(u.machine, u.unit)) ?? []);
  const lessText = less && t("less.said", {
    what: t(less.length && less.seats ? "less.both" : less.length ? "less.length" : "less.seats",
      { now: less.length && view.contextLabel(less.length.now), asked: less.length && view.contextLabel(less.length.asked), seats: less.seats?.now, seatsAsked: less.seats?.asked }),
    why: t(less.forKept ? "less.forKept" : less.backAt === null ? "less.room" : units ? "less.hours" : "less.until", { units, time: less.backAt === null ? "" : at(less.backAt) }),
  });
  const rereadsText = rereads && t(rereads.length && rereads.seats ? "remember.either" : rereads.length ? "remember.length" : rereads.seats ? "remember.seats" : "remember.lend",
    { size: rereads.length && view.contextLabel(rereads.length), seats: rereads.seats });
  return (
    <div className={`model hover-actions${m.running ? " running" : here ? "" : " absent"}${dropBefore ? " drop-before" : ""}`} onDragOver={onDragOver} onDrop={onDrop}>
      <div className="handle" role="button" tabIndex={0} draggable ref={handle} aria-label={t("arrange.moveModel", { model: view.shortName(m.name) })} title={t("arrange.handle")}
        onDragStart={(e) => { e.dataTransfer.setData(MODEL_DRAG, m.name); e.dataTransfer.effectAllowed = "move"; }} onKeyDown={onKey}><Icon of={GripVertical} /></div>
      <span className="kind" aria-hidden="true"><Icon of={drawn} /></span>
      <div>
        <div className="name">{view.shortName(m.name)}</div>
        <div className="muted small fit-line">
          {need ? <span className="fit" title={t(`fit.${fit.tone}`)}><i className={`fit-dot ${fit.tone}`} aria-hidden="true" /><span className="sr">{t(`fit.${fit.tone}`)}</span>{[need, share].filter(Boolean).join(" · ")}</span> : null}
          {later ? <span>{t("fit.later", { time: later })}</span> : null}
          {m.running && !(m.context && m.contexts.length) && keptText(m.kept) ? <span>{keptText(m.kept)}</span> : null}
        </div>
        {m.slowWithoutCard ? <div className="muted small" style={{ textWrap: "pretty" }}>{t("m.slowWithoutCard")}</div> : null}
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
        {m.running && m.seats !== null && m.seatChoices.length ? (
          <select className="small-select" aria-label={t("seats.label")} value={m.seatsAsked ?? AUTO} onChange={(e) => chooseSeats(m.name, e.target.value === AUTO ? null : Number(e.target.value))}>
            <option value={AUTO}>{[t("seats.auto"), m.seatsAsked === null ? t("seats.now", { seats: m.seats }) : null, m.seatsAsked === null ? keptText(m.kept) : null].filter(Boolean).join(" · ")}</option>
            {m.seatChoices.map((c) => (
              <option key={c.seats} value={c.seats} disabled={c.fits === false} title={c.why ?? undefined}>
                {[t("seats.now", { seats: c.seats }), c.fits !== false ? keptText(c.kept) : c.short ? t("seats.short", { more: view.gib(c.short.bytes) }) : t("seats.noFit")].filter(Boolean).join(" · ")}
              </option>
            ))}
          </select>
        ) : null}
        {[lessText, rereadsText].map((words) => words && <div key={words} className="muted small">{words}</div>)}
      </div>
      <div className="bar" role="img" aria-label={state}>
        <span className={`fill ${fit.tone}`} style={{ width: `${Math.min(100, ((fit.bytes || 0) / scale) * 100)}%` }} />
        {singleMax ? <span className="mark" style={{ left: `${Math.min(100, (singleMax / scale) * 100)}%` }} /> : null}
      </div>
      {m.downloading && !m.different ? <Downloading name={m.name} at={m.downloading} text={state} />
        : waits ? <span className="small muted stack-tight">{waits.map((words) => <span key={words}>{words}</span>)}</span>
        : <span className={`small ${m.running && !m.different ? "key-text" : "muted"}`}>{m.different ? <UpdateLinked line="m.different" /> : goes ? <><span className="at-rest">{state}</span><span className="goes">{goes}</span></> : state}</span>}
      {why || m.retired || goneLines.length ? (
        <div className="why small muted">
          {why ? <div>{why}{back?.kind === "code" && back.words ? <div lang="en">{back.words}</div> : null}</div> : null}
          <div role="status">{goneLines.map((l) => <div key={l}>{l}</div>)}</div>
          {m.retired ? (
            <div className="retired">
              <span>{t("m.retired", { model: view.shortName(m.retired) })}</span>
              {retiredStep === "switch" ? <button className="small-button" disabled={switchingFrom !== null} onClick={() => run(m.retired!)}>{t("serve.switchTo")}</button>
                : retiredStep === "download" ? <button className="small-button" onClick={() => act(() => api.downloadModel(m.retired!))}>{t("download")}</button> : null}
            </div>
          ) : null}
        </div>
      ) : null}
      {asks ? (
        <Ask lines={askLines} yes={t(asks === "files" ? "files.yes" : "cancelDownload")} no={asks === "cancel" ? t("keepDownloading") : undefined} careful onNo={() => setAsks(null)}
          onYes={() => { setAsks(null); void (asks === "files" ? act(() => api.deleteModelFiles(m.name), (e) => view.serveRefused(e.code, e.data, m.name)) : remove()); }} />
      ) : null}
      <div className="actions">
        {/* Only what ends something is offered: a download under way, or one model of several served. The files stay on the disk. */}
        {ends ? <button className="small-button" onClick={() => (m.downloadedBytes >= ASKED_FROM ? setAsks("cancel") : remove())}><Icon of={X} />{t("cancel")}</button>
          : canChange && m.served && !m.onlyServed ? <button className="small-button" onClick={() => remove()}><Icon of={Trash2} />{t("remove")}</button> : null}
        {canDownload ? <button className="small-button primary" onClick={() => act(() => api.downloadModel(m.name))}><Icon of={Download} />{t("download")}</button> : null}
        {canChange && here && !m.running && !m.measuring && !m.onlyServed && !(m.retired && !m.served)
          ? <button className="small-button shown" disabled={switchingFrom !== null && switchingFrom !== m.name} onClick={() => run(m.name)}><Icon of={Play} />{t("serve.run")}</button> : null}
        {canDelete ? <button className="small-button" onClick={() => setAsks("files")}><Icon of={Trash2} />{t("files.delete")}</button> : null}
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
