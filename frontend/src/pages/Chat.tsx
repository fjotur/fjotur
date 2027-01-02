import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { Progress } from "../api";
import { loadsAhead } from "../loadAhead";
import type { ChatMessage } from "../chats";
import { listed, titleOf } from "../chats";
import { useChats } from "../chatState";
import { useApi, useKeepLess, usePoolView } from "../data";
import type { Before } from "../host";
import * as view from "../view";
import { CopyButton, PoolStrip, StoppedForMemory, TakenOut, measuringText, shortText } from "../parts";
import { ArrowUp, Brain, Clock, Dices, Gauge, Icon, Layers, Plus, RotateCcw, Square, SquareTerminal, Trash2, X } from "../icons";

// Until that piece is here an answer is drawn as plain text, and it stays so where the piece cannot be had: the host may
// be starting again, or be a newer version that no longer has this page's own.
const Plain = ({ text }: { text: string }) => <p className="plain">{text}</p>;
const Markdown = lazy(async () => {
  for (let tries = 0; tries < 5; tries += 1) {
    try {
      return await import("../Markdown");
    } catch {
      await new Promise((r) => setTimeout(r, 3000));
    }
  }
  return { default: Plain };
});
const canCopy = typeof navigator !== "undefined" && !!navigator.clipboard;

export function Chat() {
  const { t } = useTranslation();
  const { models, machines, labelOf, noPool } = usePoolView();
  const { chats, openId, open, writing, before, readings, progress, waiting, queued, dropQueued, openChat, removeChat, deleted, undoRemove, send, again, stop } = useChats();
  const api = useApi(), keepLess = useKeepLess();
  const typing = useMemo(() => loadsAhead((model) => api.loadAhead(model)), [api]);
  const held = view.holdingToo(machines, models);
  const stopped = noPool ? [] : view.stoppedForMemory(machines);
  const runnable = models.filter((m) => m.running);
  const measuring = models.find((m) => m.measuring) || null;
  // The pool's model that does not fit: what would make it.
  const short = models.find((m) => m.whyNot && m.short) || null;
  const [model, setModel] = useState<string>("");
  const [think, setThink] = useState(true);
  const input = useRef<HTMLInputElement>(null);
  const runs = (name?: string) => !!name && runnable.some((m) => m.name === name);
  // A conversation goes on with the model it was asked of, while that model still runs.
  const chosen = (runs(model) && model) || (runs(open?.model) && open!.model) || runnable[0]?.name || "";
  const current = runnable.find((m) => m.name === chosen) || null;
  const ask = { model: chosen, thinking: current?.thinking === "optional" ? think : undefined };
  const busy = writing !== null || waiting !== null;
  const here = writing !== null && writing.chatId === openId;
  const waitingHere = waiting !== null && waiting.chatId === openId;
  const messages = open?.messages ?? [];
  const last = messages[messages.length - 1];
  const asked = models.find((m) => m.name === writing?.model) ?? null; // what is chosen meanwhile is for the next message

  // What is happening, for those who listen, and that it is over: read out by one element that stays, since a region that
  // goes with its words says nothing of their going.
  const stage = waitingHere ? "busy" : here ? view.chatStage(before, last ?? null, asked?.warmth ?? null) : null;
  const [heard, setHeard] = useState<{ chat: string | null; words: string }>({ chat: null, words: "" });
  useEffect(() => {
    if (stage) setHeard({ chat: openId, words: t(`stage.${stage}`) });
    else setHeard((was) => (was.words && was.chat === openId ? { ...was, words: t("stage.over") } : { chat: null, words: "" }));
  }, [stage, openId, t]);

  const choose = (id: string | null) => {
    openChat(id);
    setModel("");
  };
  // While an answer is written or waited for, what is sent waits its turn; the stop button is its own.
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const text = input.current?.value.trim();
    if (!text || !chosen) return;
    input.current!.value = "";
    send(text, ask);
  };

  return (
    <main className="page chat-page">
      <aside className="chats" aria-label={t("chats")}>
        <button type="button" className="small-button" onClick={() => choose(null)} disabled={openId === null}><Icon of={Plus} />{t("newChat")}</button>
        <ul>
          {listed(chats, deleted).map(({ chat: c, deleted: gone }) => gone ? (
            <li key={c.id} className="gone" role="status">
              <span>{t("chatDeleted")}</span>
              <button type="button" className="link" onClick={() => undoRemove(c.id)}>{t("undo")}</button>
            </li>
          ) : (
            <li key={c.id} className={c.id === openId ? "on" : ""}>
              <button type="button" className="title" aria-current={c.id === openId ? "true" : undefined} onClick={() => choose(c.id)}>
                {writing?.chatId === c.id ? <span className="dot computing" aria-hidden="true" /> : null}
                <span>{titleOf(c)}</span>
              </button>
              <button type="button" className="remove icon-only" aria-label={t("deleteChat")} onClick={() => removeChat(c.id)}><Icon of={Trash2} /></button>
            </li>
          ))}
        </ul>
      </aside>
      <section className="chat">
        {runnable.length ? (
          <div className="chat-head">
            <label className="sr" htmlFor="model">{t("model")}</label>
            <select id="model" className="field" value={chosen} onChange={(e) => setModel(e.target.value)}>
              {runnable.map((m) => <option key={m.name} value={m.name}>{view.shortName(m.name)}</option>)}
            </select>
            {current?.thinking === "optional" ? (
              <button type="button" className={think ? "chip on" : "chip"} aria-pressed={think} onClick={() => setThink(!think)} disabled={busy}>
                <Icon of={Brain} />{t("thinkSwitch")}
              </button>
            ) : null}
          </div>
        ) : noPool === "taken_out" ? <TakenOut /> : stopped.length && !held.length ? null : (
          <div className="stack tight muted">
            <span>{noPool === "driver_unreachable" ? t("chatNoPool") : held.length ? t("noModelHeld", { names: held.join(t("listSep")) }) : measuring?.measuring ? measuringText(t, measuring.measuring) : t("noModel")}</span>
            {short?.short && !stopped.length ? <span>{view.shortName(short.name)} · {shortText(t, short.short, labelOf)}</span> : null}
          </div>
        )}
        {!messages.length && runnable.length ? <a className="with-icon muted small coding-link" href="#/api?tab=coding"><Icon of={SquareTerminal} />{t("chatUseCoding")}</a> : null}
        <div className="chat-log">
          {messages.map((m, i) => (m.role === "user"
            ? <p className="ask" key={i}>{m.content}</p>
            : <Answer key={i} message={m} writing={here && i === messages.length - 1} onAgain={!busy && i === messages.length - 1 && chosen ? () => again(ask) : null} />))}
        </div>
        {queued && queued.chatId === openId ? (
          <div className="ask queued">
            <p>{queued.text}</p>
            <span className="queued-foot">
              <span className="muted small with-icon"><Icon of={Clock} />{t("queued")}</span>
              <button type="button" className="act small" onClick={dropQueued}><Icon of={X} />{t("dropQueued")}</button>
            </span>
          </div>
        ) : null}
        <p className="sr" role="status">{heard.words}</p>
        <form className="compose" onSubmit={submit}>
          {!runnable.length ? stopped.map((m) => (
            <StoppedForMemory key={m.name} stopped={m.stopped} keepLess={m.own ? keepLess : undefined} label={machines.length > 1 ? m.label : undefined}
              adjust={m.own ? <a className="button small-button" href="#/device?memory">{t("stopped.adjust")}</a> : null} />
          )) : null}
          {waitingHere ? <Stage stage="busy" since={waiting.since} retryAt={waiting.at} />
            : here && stage ? <Stage stage={stage} since={writing.since} before={before} readings={readings} progress={progress} model={asked} machines={machines} />
            : null}
          <label className="sr" htmlFor="msg">{t("compose")}</label>
          <input id="msg" ref={input} className="field grow" type="text" placeholder={t(busy ? "composeQueue" : "compose")} autoComplete="off" disabled={!chosen}
            onInput={() => typing(chosen, current?.warmth ?? null)} />
          {busy
            ? <button className="primary round" type="button" aria-label={t("chatStop")} onClick={stop}><Icon of={Square} /></button>
            : <button className="primary round" type="submit" aria-label={t("send")} disabled={!chosen}><Icon of={ArrowUp} /></button>}
        </form>
      </section>
    </main>
  );
}

// What is happening to the message sent, in one place from when it goes out until its answer is over: how far, how fast,
// and how long it has waited. Only the stage's own word is read out to those who listen, not each second.
const WAIT_SHOWN_S = 3; // a wait shorter than this is not worth a clock

function Stage({ stage, since, retryAt, before = null, readings = [], progress = null, model = null, machines = [] }: {
  stage: view.ChatStage | "busy"; since: number; retryAt?: number; before?: Before | null; readings?: view.PaceReading[];
  progress?: Progress | null; model?: view.ModelView | null; machines?: view.MachineView[];
}) {
  const { t } = useTranslation();
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const at = Math.max(now, (readings[readings.length - 1]?.at ?? 0) * 1000);
  const waited = (at - since) / 1000;
  const computing = stage === "reading" || stage === "thinking" || stage === "writing";
  const written = stage === "thinking" || stage === "writing";
  const read = before?.kind === "reading" && stage === "reading" ? before.reading : null;
  const loaded = stage === "loading" ? model?.warmth?.progress ?? null : null;
  const share = read ? (read.done / read.total) * 100 : loaded;
  const left = read ? view.leftToRead(readings, read.total, at / 1000) : stage === "loading" ? model?.warmth?.etaS ?? null : null;

  const said: string[] = [];
  if (stage === "busy" && retryAt !== undefined) {
    const s = Math.max(0, Math.ceil((retryAt - now) / 1000));
    said.push(s >= 90 ? t("stage.retryMin", { n: Math.ceil(s / 60) }) : t("stage.retryS", { n: s }));
  }
  if (before?.kind === "queued" && stage === "queued" && before.ahead !== null) said.push(before.ahead > 0 ? t("stage.ahead", { n: before.ahead }) : t("stage.next"));
  if (read) said.push(t("stage.readOf", { done: read.done.toLocaleString(), total: read.total.toLocaleString() }));
  if (loaded !== null) said.push(`${loaded}%`);
  if (left !== null) said.push(left < 10 ? t("stage.leftSoon") : left <= 60 ? t("stage.leftS", { n: Math.ceil(left / 10) * 10 }) : t("stage.leftMin", { n: Math.ceil(left / 60) }));
  else if (!written && stage !== "busy" && waited >= WAIT_SHOWN_S) said.push(t("stage.waited", { t: view.clockText(waited) }));
  if (written && progress) said.push(t("tokensWritten", { n: progress.tokens.toLocaleString() }));

  return (
    <div className="live">
      {share !== null ? (
        <div className="bar" role="progressbar" aria-label={t(`stage.${stage}`)} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.floor(share)}><i className="now" style={{ width: `${share}%` }} /></div>
      ) : written && model?.layerRanges ? <PoolStrip model={model} machines={machines} thin /> : null}
      <div className="live-line">
        <span className="stage"><span className={computing ? "dot computing" : "dot"} aria-hidden="true" />{t(`stage.${stage}`)}</span>
        {written && progress?.perSecond ? <span className="speed"><Icon of={Gauge} /><b>{Math.round(progress.perSecond)}</b><span className="muted small">{t("perSecondUnit")}</span></span> : null}
        {said.map((text) => <span className="muted small said" key={text}>{text}</span>)}
      </div>
    </div>
  );
}

function Answer({ message, writing, onAgain }: { message: ChatMessage; writing: boolean; onAgain: (() => void) | null }) {
  const { labelOf } = usePoolView();
  const { t } = useTranslation();
  const note = view.replyNote(message.extra);
  const bits: string[] = [];
  const marks: { icon: typeof Gauge; text: string; key?: boolean }[] = [];
  const served = message.extra?.served_by;
  if (message.stopped) bits.push(t("chatStopped"));
  if (message.broken) bits.push(t("chatBroken"));
  if (message.faulted) bits.push(t("chatFaultedMid"));
  if (message.extra?.cutShort) bits.push(t("cutShort"));
  if (served?.layers?.length) marks.push({ icon: Layers, text: served.layers.map((r) => `${labelOf(r.device.split(".")[0])} ${r.first}–${r.last}`).join(" · ") });
  if (served?.carries) bits.push(t("handedOver"));
  const loadMs = message.extra?.served_by?.load_ms ?? message.extra?.load_ms;
  // A load too short to notice is not worth a word; a short one keeps its tenth of a second.
  if (loadMs && loadMs >= 300) bits.push(t("loadWaited", { s: loadMs < 10000 ? (loadMs / 1000).toFixed(1) : Math.round(loadMs / 1000) }));
  if (message.perSecond) marks.unshift({ icon: Gauge, text: t("tokensPerSecond", { n: Math.round(message.perSecond) }), key: true });
  if (note.greedy) bits.push(t("greedy"));
  if (note.seed !== null) marks.push({ icon: Dices, text: t("seedNote", { seed: note.seed }) });
  if (note.interrupted) bits.push(note.interrupted.kind === "held" ? t("interruptedHeld", { list: note.interrupted.machines.map((m) => labelOf(m.machine)).join(t("listSep")) })
    : note.interrupted.kind === "noRoom" ? (note.interrupted.read ? t("interruptedNoRoomAt", { n: note.interrupted.read.toLocaleString() }) : t("interruptedNoRoom"))
    : t("interruptedOffline"));
  const parts = view.replyParts(message.reasoning || "", message.content);
  const seconds = (to: number) => Math.max(1, Math.round((to - (message.thinkFrom ?? to)) / 1000));
  return (
    <article className="answer">
      {parts.thinking !== null ? (
        <details className="thought">
          <summary>{message.thinkTo !== undefined ? t("thoughtFor", { s: seconds(message.thinkTo) }) : t("thinkingFor", { s: seconds(Date.now()) })}</summary>
          <p>{parts.thinking}</p>
        </details>
      ) : null}
      {message.failed ? <p>{t(message.failed.key, message.failed.vars ?? {})}</p>
        : parts.answer ? <Suspense fallback={<Plain text={parts.answer} />}><Markdown text={parts.answer} /></Suspense>
        : parts.thinking === null && writing ? <p /> : null}
      {bits.length || marks.length || (!writing && (parts.answer || onAgain)) ? (
        <div className="answer-foot">
          {marks.map((m) => <span key={m.text} className={m.key ? "small with-icon mark key" : "muted small with-icon mark"}><Icon of={m.icon} />{m.text}</span>)}
          {bits.length ? <span className="muted small">{bits.join(" · ")}</span> : null}
          {!writing ? (
            <span className="acts">
              {canCopy && parts.answer ? <CopyButton text={parts.answer} className="act small" icon /> : null}
              {onAgain ? <button type="button" className="act small" onClick={onAgain}><Icon of={RotateCcw} />{t("answerAgain")}</button> : null}
            </span>
          ) : null}
        </div>
      ) : null}
    </article>
  );
}
