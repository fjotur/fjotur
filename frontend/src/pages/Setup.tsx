// A machine with no pool yet: pick a model, say how much memory to keep, and make the pool, without a terminal.
// Then the same screen follows the host through starting, downloading and measuring (docs/web-api.md, "還沒有池子時").
import { useEffect, useRef, useState, type RefObject } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { ApiError } from "../api";
import { useAct, useApi, usePoolView, useSetup } from "../data";
import type { NewPool, Setup as SetupData, SetupMaking, ShortHere } from "../host";
import { downloadedOf, fitTone, SETUP_STEPS, setupCounted, setupFits, setupGroups, setupLayout, setupLendable, setupLost, setupRecommended, setupShort, setupStep, shortageNow, shortageSaid, shortName, type SetupLayout, type Shortage } from "../view";
import { KeepLessButton, Question, StoppedForMemory, Told, shortageWords, forText, paceText, useDownloadPace } from "../parts";

const COUNTING_MS = 10_000; // a host that has just started counts what it can lend for some seconds, or for as long as it takes to build an engine
const gib = (n: number) => (Math.round(n * 10) / 10).toString();
const given = (n: number | null) => (n === null ? undefined : gib(n)); // nothing, not 0, where the host cannot say

export function Setup() {
  const { setup, answeredAt } = useSetup();
  // What was asked for, kept past the change of screens: trying again asks for the same, what its owner keeps included.
  const asked = useRef<NewPool | null>(null);
  if (!setup) return null;
  return setup.stage === "creating" ? <Making setup={setup} answeredAt={answeredAt} asked={asked} /> : <Choose setup={setup} asked={asked} />;
}

type Asked = RefObject<NewPool | null>;
function useCreate(asked: Asked) {
  const api = useApi();
  const client = useQueryClient();
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<{ words: string; short?: Shortage } | null>(null);
  const create = async (pool: NewPool) => {
    asked.current = pool;
    setBusy(true);
    setFailed(null);
    try {
      await api.createPool(pool);
      await client.invalidateQueries({ queryKey: ["setup"] });
    } catch (e) {
      const code = e instanceof ApiError ? e.code : "";
      const lacks = code === "does_not_fit" ? (e as ApiError).data.shortage as ShortHere | undefined : undefined; // less is free than when the page last heard
      if (lacks) await client.invalidateQueries({ queryKey: ["setup"] }); // so what is said now is what there is now
      setFailed(lacks ? { words: t("stopped.lacks", { gib: lacks.lacks_gib.toFixed(1) }), short: shortageSaid(lacks, (e as ApiError).data.can_anyway === true) }
        : { words: code === "network_not_ready" ? t("setup.net.title") : code === "nothing_to_lend" ? t("setup.err.nothing_to_lend") : t("errorGeneric", { msg: (e as Error).message }) });
    } finally {
      setBusy(false);
    }
  };
  return { create, busy, failed: failed?.words ?? null, short: failed?.short ?? null, forget: () => setFailed(null) };
}

function Choose({ setup, asked }: { setup: SetupData; asked: Asked }) {
  const { t } = useTranslation();
  const { create, busy, failed, short, forget } = useCreate(asked);
  const fallback = setup.models.find((m) => m.default) ?? setup.models[0];
  const [picked, setPicked] = useState<string | null>(asked.current?.model ?? (setup.creating?.error ? setup.creating.model : null)); // as asked for, for one sent back to choose again; until its owner picks one, the host's, which moves with the memory free
  const model = picked ?? fallback?.name ?? "";
  const recommended = setupRecommended(setup.models);
  // Nothing is asked before the host has counted, or its guesses would change under whoever is choosing. Where that takes long
  // the pool can be made all the same: the host works out the amounts itself, and none is shown until then.
  const counted = setupCounted(setup);
  const [waited, setWaited] = useState(false);
  useEffect(() => {
    const id = setTimeout(() => setWaited(true), COUNTING_MS);
    return () => clearTimeout(id);
  }, []);
  const [atFirst] = useState(() => setupLayout(setup));
  const decided = useRef<SetupLayout | null>(atFirst);
  const [keepText, setKeepText] = useState(String((asked.current ?? setup.memory).keep_free_gib ?? ""));
  if (picked === null && keepText === "") decided.current ??= setupLayout(setup); // counted only once somebody is choosing, it moves nothing
  const layout = decided.current;
  const keep = keepText.trim() === "" ? null : Number(keepText);
  const keepOk = keep === null || (Number.isFinite(keep) && keep >= 0 && keep <= (setup.machine.memory_total_gib ?? Infinity));
  const lendable = setupLendable(setup, keepOk ? keep : null);
  const chosen = setup.models.find((m) => m.name === model);
  const lacking = chosen && keepOk ? shortageNow(chosen, setup, keep, short) : null;
  const [asking, setAsking] = useState(false);
  const [tried, setTried] = useState(false); // again, and turned away again: said as such, or the button would seem to do nothing
  useEffect(() => { if (short) setAsking(true); }, [short]);
  // It was said of the model and the amount asked for then, not of what is chosen since.
  useEffect(() => forget(), [keepText, picked]);
  // Short of memory now, a pool would be made that cannot answer: what to do about it is asked first. One for a model that
  // needs another machine is made all the same, to add that machine to.
  const ready = setup.network.ready && keepOk && Boolean(model) && !busy;
  const make = (kept: number | null, anyway = false) => create({ model, keep_free_gib: kept, lend_at_most_gib: setup.memory.lend_at_most_gib, ...(anyway ? { anyway } : {}) });
  const modelSection = (
    <section className="stack">
      <h2>{t("setup.model")}</h2>
      <div className="picks" role="radiogroup" aria-label={t("setup.model")}>
        {setupGroups(setup.models, layout).map((g, gi) => (
          <div key={g.id} className="pick-group" role="group" aria-labelledby={`pick-group-${gi}`}>
            <h3 id={`pick-group-${gi}`}>{g.label}</h3>
            {g.models.map((m) => (
              <Pick key={m.name} m={m} setup={setup} keep={keepOk ? keep : null} checked={model === m.name} recommended={m.name === recommended} pick={() => setPicked(m.name)} />
            ))}
          </div>
        ))}
      </div>
    </section>
  );
  const memorySection = (
    <section className="stack">
      <h2>{t("memoryTitle")}</h2>
      <label className="keep">
        <span className="name">{t("keepFree")}</span>
        <input className="field" type="number" min={0} max={setup.machine.memory_total_gib ?? undefined} step={1} inputMode="decimal"
          value={keepText} placeholder={given(counted ? setup.memory.keep_free_default_gib : null)} aria-invalid={!keepOk}
          onChange={(e) => setKeepText(e.target.value)} />
        <span className="small">GB</span>
      </label>
      {lendable === null ? null : <span>{t("setup.lend", { gib: gib(lendable) })}</span>}
    </section>
  );
  return (
    <main className="page setup">
      <section className="stack">
        <h1>{t("setup.title")}</h1>
        <span className="muted">{setup.machine.name}{setup.machine.memory_total_gib === null ? null : ` · ${gib(setup.machine.memory_total_gib)} GB`}</span>
        {(setup.machine.unused ?? []).map((c, i) => (
          <span className="muted small" key={i}>{[c.model ?? t(`kind.${c.kind}`, { defaultValue: c.kind }), c.memory_total_bytes ? `${Math.round(c.memory_total_bytes / 2 ** 30)} GB` : null, t("unused")].filter(Boolean).join(" · ")}</span>
        ))}
      </section>
      {setup.network.problems.length ? (
        <section className="stack" role="alert">
          {setup.network.problems.map((p) => (
            <p key={p.code} className="key-text">{t(`setup.net.${p.code}`, { msg: p.message, defaultValue: p.message })}</p>
          ))}
        </section>
      ) : null}
      {!counted && !waited ? <p className="muted" role="status">{t("setup.counting")}</p> : (
        <>
          {layout?.memoryFirst ? <>{memorySection}{modelSection}</> : <>{modelSection}{memorySection}</>}
          <div className="row">
            <button className="primary" disabled={!ready} onClick={() => (lacking ? setAsking(true) : void make(keep))}>
              {t("setup.create")}
            </button>
            {failed && !short ? <span className="key-text" role="alert">{failed}</span> : null}
          </div>
          {asking ? <ShortOfMemory lacking={lacking} busy={busy} still={tried && Boolean(short)} again={() => { setTried(true); void make(keep); }} anyway={() => void make(keep, true)} no={() => { setAsking(false); setTried(false); forget(); }}
            keepLess={(k) => { setKeepText(k.typed === null ? "" : gib(k.typed)); void make(k.typed, true); }} /> : null}
        </>
      )}
      <Told ask={t("setup.join")} how="setup.joinHow" />
    </main>
  );
}

// Asked before a pool is made that there is too little memory for now: how much there is, how much is missing, and what can
// be done about it, each its own button. Keeping less comes first and has the focus wherever that would do: on a small
// computer closing programs seldom does. The figures go on as the host says them, so that button can come and go; once
// there is room, there is only the pool to make.
export function ShortOfMemory({ lacking, busy, still, again, anyway, keepLess, no }: { lacking: Shortage | null; busy: boolean; still: boolean; again: () => void; anyway: () => void; keepLess: (keep: NonNullable<Shortage["keep"]>) => void; no: () => void }) {
  const { t } = useTranslation();
  const said = !lacking ? t("setup.short.room") : lacking.unfit ? t("setup.short.unfit") : lacking.starts ? t("setup.short.tight") : shortageWords(t, lacking, still);
  const keep = lacking?.keep ?? null;
  const ways = useRef<HTMLDivElement>(null);
  useEffect(() => { // the button that had the focus went: the first of those left has it
    if (!ways.current?.contains(document.activeElement)) ways.current?.querySelector("button")?.focus();
  }, [keep === null]);
  const wait = (go: () => void) => () => { if (!busy) go(); }; // (not disabled meanwhile: the focus would be lost)
  return (
    <Question label={said} onNo={no}>
      <p role="status">{said}</p>
      <div className="ways" ref={ways} aria-busy={busy}>
        {keep ? <KeepLessButton keep={keep} primary onClick={wait(() => keepLess(keep))} /> : null}
        {!lacking ? <button type="button" className="primary" onClick={wait(again)}>{t("setup.create")}</button>
          : lacking.close && !lacking.starts ? <button type="button" className={keep ? undefined : "primary"} onClick={wait(again)}>{t("setup.short.again")}</button> : null}
        {lacking?.starts ? <button type="button" onClick={wait(anyway)}>{t("setup.short.anyway")}</button> : null}
        <button type="button" onClick={no}>{t(lacking?.unfit ? "setup.short.ok" : "setup.short.not")}</button>
      </div>
    </Question>
  );
}

// One model to choose: about how much memory it takes, coloured as on the Models screen by how much that is of what would
// be lent; what there is to download; and whether it fits.
function Pick({ m, setup, keep, checked, recommended, pick }: { m: SetupData["models"][number]; setup: SetupData; keep: number | null; checked: boolean; recommended: boolean; pick: () => void }) {
  const { t } = useTranslation();
  const fits = setupFits(m, setup, keep), short = setupShort(m, setup, keep), lendable = setupLendable(setup, keep);
  // Red is for what does not fit: one that has just what it takes to start is tight at most, and so is one only the host can tell of.
  const share = fitTone(m.needs_gib != null && lendable ? m.needs_gib / lendable : null, lendable, fits);
  const tone = fits !== false && share === "red" ? "orange" : share;
  return (
    <label className="pick">
      <input type="radio" name="model" value={m.name} checked={checked} onChange={pick} />
      <span className="pick-name">
        <span className="name">{m.short}</span>
        {m.needs_gib == null ? null : <span className="fit small muted"><i className={`fit-dot ${tone}`} aria-hidden="true" />{t("setup.memory", { gib: gib(m.needs_gib) })}</span>}
      </span>
      <span className="muted small">{m.downloaded ? t("setup.downloaded") : t("setup.size", { gib: gib(m.size_gib) })}</span>
      <span className={fits ? "small" : "small muted"}>{fits && recommended ? `${t("setup.recommended")} · ` : ""}{fits === null ? "" : short ? t("stopped.lacks", { gib: gib(short.lacksGib) }) : t(fits ? "setup.fits" : "setup.needsMore")}</span>
    </label>
  );
}

function Making({ setup, answeredAt, asked }: { setup: SetupMaking; answeredAt: number; asked: Asked }) {
  const { t } = useTranslation();
  const { create, busy, failed } = useCreate(asked);
  const making = setup.creating;
  const reached = useRef(0);
  // The button that was pressed went with the screen before: the keyboard goes on from here.
  const title = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (!document.activeElement || document.activeElement === document.body) title.current?.focus({ preventScroll: true }); }, []);
  const current = setupStep(making, reached.current);
  useEffect(() => { reached.current = current; });
  const short = shortName(making?.model);
  const lost = setupLost(true, answeredAt, Date.now() / 1000);
  const error = making?.error;
  // Stepping aside is not a failure: it carries on by itself, so there is nothing to retry.
  const held = error?.code === "held";
  const pace = useDownloadPace(making?.model ?? "", making?.step === "downloading" ? making.done_bytes : undefined, making?.total_bytes);
  // By the host's word alone, not counted on here: it stands still where the host has stopped answering.
  const time = making && making.step_for_s != null && SETUP_STEPS.indexOf(making.step) === current ? making.step_for_s : null;
  const goesOn = [making?.doing === "building" ? t("setup.building") : "", time === null ? "" : forText(t, time),
    making?.step === "measuring" && time !== null && time < 60 ? t("setup.underAMinute") : ""].filter(Boolean).join(" · ");
  const retry = () => making && create(asked.current?.model === making.model ? asked.current : { model: making.model });
  return (
    <main className="page setup">
      <h1 ref={title} tabIndex={-1}>{t("setup.making")}</h1>
      {/* Only the step is read out to those who listen. What counts on beside it changes every second or two, and inside a
          live region Safari's VoiceOver reads each change, whatever a part of it says of itself. */}
      <p className="sr" role="status">{error || lost ? "" : t(`setup.step.${SETUP_STEPS[current]}`, { model: short })}</p>
      <ol className="making">
        {SETUP_STEPS.map((step, i) => (
          <li key={step} className={i < current ? "done" : i === current ? (error && !held ? "stuck" : "on") : ""}>
            <span className="dot" />
            <div className="stack grow">
              <span>{t(step === "measuring" && i > current ? "setup.toMeasure" : `setup.step.${step}`, { model: short })}</span>
              {step === "downloading" && i === current && making?.total_bytes ? (
                <>
                  <div className="bar"><div className="fill key" style={{ width: `${Math.round((100 * (making.done_bytes ?? 0)) / making.total_bytes)}%` }} /></div>
                  <span className="muted small">{downloadedOf(making.done_bytes ?? 0, making.total_bytes)}{pace && !error ? ` · ${paceText(t, pace)}` : ""}</span>
                </>
              ) : i === current && goesOn && !error && !lost ? <span className="muted small">{goesOn}</span> : null}
            </div>
          </li>
        ))}
      </ol>
      {held && !lost ? (
        <div className="stack" aria-live="polite">
          {error!.for === "memory" ? <KeepLess held={t("setup.held", { why: t("heldFor.memory") })} />
            : <p>{error!.for ? t("setup.held", { why: t(`heldFor.${error!.for}`, { defaultValue: error!.for }) }) : t("setup.heldPlain")}</p>}
        </div>
      ) : error || lost ? (
        // (With a disk not connected there is nothing to press: the host goes on once it is.)
        <div className="stack" role="alert">
          <p className="key-text">
            {lost ? t("setup.err.lost") : t(`setup.err.${error!.code}`, { msg: error!.error, defaultValue: error!.error })}
          </p>
          {error?.code === "cannot_join" ? (
            // Turned away by the meeting point: trying again gives the same answer, so the way on is a report.
            <div className="row"><a className="button" href="https://github.com/fjotur/fjotur/issues/new" target="_blank" rel="noreferrer">{t("setup.report")}</a></div>
          ) : error && !["nothing_to_lend", "disk_disconnected"].includes(error.code) ? (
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
// reachable until the pool is made, so the field is here; a lower amount makes room, and the model
// comes when it is tried again. One that has not started yet says all that itself, with the amount that would do.
function KeepLess({ held }: { held: string }) {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  const client = useQueryClient();
  const { status, machines } = usePoolView();
  // Where the machine's own report does not say either what is kept, there is still the field to fill in.
  const memory = status?.yield?.memory ?? null;
  // A report written before another amount was set speaks of the one before.
  const [changedAt, setChangedAt] = useState(0);
  const stopped = (status?.at ?? 0) > changedAt ? machines.find((m) => m.own)?.stopped : null;
  const save = async (text: string) => {
    const v = text.trim() === "" ? null : Number(text);
    if (v !== null && (!Number.isFinite(v) || v < 0 || v > (memory?.total_gib ?? Infinity))) return;
    if (memory && v === memory.keep_free_gib) return;
    if (await act(() => api.setYield({ keep_free_gib: v }))) setChangedAt(Date.now() / 1000);
    await client.invalidateQueries({ queryKey: ["status"] });
  };
  const lower = (gib: number) => save(String(gib));
  if (stopped?.notStarted !== undefined) return <StoppedForMemory stopped={stopped} keepLess={lower} />;
  return (
    <div className="stack">
      <p>{held}</p>
      {stopped ? <StoppedForMemory stopped={stopped} /> : null}
      <p className="muted">{t("setup.heldMemory")}</p>
      <label className="keep">
        <span className="name">{t("keepFree")}</span>
        <input className="field" type="number" min={0} max={memory?.total_gib ?? undefined} step={1} inputMode="decimal"
          key={`keep-${memory?.keep_free_gib}`} defaultValue={memory?.keep_free_gib ?? ""} placeholder={given(memory?.keep_free_default_gib ?? null)}
          onBlur={(e) => save(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }} />
        <span className="small">GB</span>
      </label>
    </div>
  );
}
