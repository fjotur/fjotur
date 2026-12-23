import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { ChatMessage } from "../chats";
import { titleOf } from "../chats";
import { useChats } from "../chatState";
import { usePoolView } from "../data";
import * as view from "../view";
import { CopyButton, PoolStrip, measuringText, shortText, warmthText } from "../parts";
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
  const { chats, openId, open, writing, reading, progress, waiting, queued, dropQueued, openChat, removeChat, send, again, stop } = useChats();
  const held = view.holding(machines);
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
          {chats.map((c) => (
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
        ) : (
          <div className="stack tight muted">
            <span>{noPool === "driver_unreachable" ? t("chatNoPool") : held.length ? t("noModelHeld", { names: held.join(t("listSep")) }) : measuring?.measuring ? measuringText(t, measuring.measuring) : t("noModel")}</span>
            {short?.short ? <span>{view.shortName(short.name)} · {shortText(t, short.short, labelOf)}</span> : null}
          </div>
        )}
        {!messages.length && runnable.length ? <a className="with-icon muted small coding-link" href="#/api?tab=coding"><Icon of={SquareTerminal} />{t("chatUseCoding")}</a> : null}
        <div className="chat-log">
          {messages.map((m, i) => (m.role === "user"
            ? <p className="ask" key={i}>{m.content}</p>
            : <Answer key={i} message={m} writing={here && i === messages.length - 1} onAgain={!busy && i === messages.length - 1 && chosen ? () => again(ask) : null} />))}
        </div>
        {waitingHere ? <WaitingLine at={waiting.at} /> : here && reading ? (
          <p className="muted small" role="status">{t("readingPrompt", { done: reading.done.toLocaleString(), total: reading.total.toLocaleString() })}</p>
        ) : here && !last?.content && !last?.reasoning && current?.warmth && current.warmth.state !== "warm" ? (
          // The pool may still say cold for a moment after the question went out; by then it is already loading.
          <p className="muted small" role="status">{current.warmth.state === "cold" ? t("warmth.warmingUnknown") : warmthText(t, current.warmth)}</p>
        ) : null}
        {queued && queued.chatId === openId ? (
          <div className="ask queued">
            <p>{queued.text}</p>
            <span className="queued-foot">
              <span className="muted small with-icon"><Icon of={Clock} />{t("queued")}</span>
              <button type="button" className="act small" onClick={dropQueued}><Icon of={X} />{t("dropQueued")}</button>
            </span>
          </div>
        ) : null}
        <form className="compose" onSubmit={submit}>
          {here && current?.layerRanges && !reading ? (
            <div className="live" role="status">
              <PoolStrip model={current} machines={machines} thin />
              <div className="live-line">
                <span className="speed"><Icon of={Gauge} /><b>{progress?.perSecond ? Math.round(progress.perSecond) : "—"}</b><span className="muted small">{t("perSecondUnit")}</span></span>
                <span className="muted small">{progress ? t("tokensWritten", { n: progress.tokens.toLocaleString() }) : ""}</span>
              </div>
            </div>
          ) : null}
          <label className="sr" htmlFor="msg">{t("compose")}</label>
          <input id="msg" ref={input} className="field grow" type="text" placeholder={t(busy ? "composeQueue" : "compose")} autoComplete="off" disabled={!chosen} />
          {busy
            ? <button className="primary round" type="button" aria-label={t("chatStop")} onClick={stop}><Icon of={Square} /></button>
            : <button className="primary round" type="submit" aria-label={t("send")} disabled={!chosen}><Icon of={ArrowUp} /></button>}
        </form>
      </section>
    </main>
  );
}

// A busy pool: when the question goes out again by itself, counted down.
function WaitingLine({ at }: { at: number }) {
  const { t } = useTranslation();
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const s = Math.max(0, Math.ceil((at - now) / 1000));
  return <p className="muted small with-icon" role="status"><Icon of={Clock} />{s >= 90 ? t("chatWaitingMin", { n: Math.ceil(s / 60) }) : t("chatWaitingS", { n: s })}</p>;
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
