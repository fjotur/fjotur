import { lazy, Suspense, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { ChatMessage } from "../chats";
import { titleOf } from "../chats";
import { useChats } from "../chatState";
import { usePoolView } from "../data";
import * as view from "../view";
import { CopyButton, measuringText, warmthText } from "../parts";

const Markdown = lazy(() => import("../Markdown"));
const canCopy = typeof navigator !== "undefined" && !!navigator.clipboard;

export function Chat() {
  const { t } = useTranslation();
  const { models, machines } = usePoolView();
  const { chats, openId, open, writing, reading, openChat, removeChat, send, again, stop } = useChats();
  const held = view.holding(machines);
  const runnable = models.filter((m) => m.running);
  const measuring = models.find((m) => m.measuring) || null;
  const [model, setModel] = useState<string>("");
  const [think, setThink] = useState(true);
  const input = useRef<HTMLInputElement>(null);
  const runs = (name?: string) => !!name && runnable.some((m) => m.name === name);
  // A conversation goes on with the model it was asked of, while that model still runs.
  const chosen = (runs(model) && model) || (runs(open?.model) && open!.model) || runnable[0]?.name || "";
  const current = runnable.find((m) => m.name === chosen) || null;
  const ask = { model: chosen, thinking: current?.thinking === "optional" ? think : undefined };
  const busy = writing !== null;
  const here = busy && writing.chatId === openId;
  const messages = open?.messages ?? [];
  const last = messages[messages.length - 1];

  const choose = (id: string | null) => {
    openChat(id);
    setModel("");
  };
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return stop();
    const text = input.current?.value.trim();
    if (!text || !chosen) return;
    input.current!.value = "";
    send(text, ask);
  };

  return (
    <main className="page chat-page">
      <aside className="chats" aria-label={t("chats")}>
        <button type="button" className="small-button" onClick={() => choose(null)} disabled={openId === null}>{t("newChat")}</button>
        <ul>
          {chats.map((c) => (
            <li key={c.id} className={c.id === openId ? "on" : ""}>
              <button type="button" className="title" aria-current={c.id === openId ? "true" : undefined} onClick={() => choose(c.id)}>
                {writing?.chatId === c.id ? <span className="dot computing" aria-hidden="true" /> : null}
                <span>{titleOf(c)}</span>
              </button>
              <button type="button" className="remove" aria-label={t("deleteChat")} onClick={() => removeChat(c.id)}>×</button>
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
              <label className="switch">
                <input type="checkbox" checked={think} onChange={(e) => setThink(e.target.checked)} disabled={busy} />
                {t("thinkSwitch")}
              </label>
            ) : null}
          </div>
        ) : <p className="muted">{held.length ? t("noModelHeld", { names: held.join(t("listSep")) }) : measuring?.measuring ? measuringText(t, measuring.measuring) : t("noModel")}</p>}
        <div className="chat-log">
          {messages.map((m, i) => (m.role === "user"
            ? <p className="ask" key={i}>{m.content}</p>
            : <Answer key={i} message={m} writing={here && i === messages.length - 1} onAgain={!busy && i === messages.length - 1 && chosen ? () => again(ask) : null} />))}
        </div>
        {here && reading ? (
          <p className="muted small" role="status">{t("readingPrompt", { done: reading.done.toLocaleString(), total: reading.total.toLocaleString() })}</p>
        ) : here && !last?.content && !last?.reasoning && current?.warmth && current.warmth.state !== "warm" ? (
          // The pool may still say cold for a moment after the question went out; by then it is already loading.
          <p className="muted small" role="status">{current.warmth.state === "cold" ? t("warmth.warmingUnknown") : warmthText(t, current.warmth)}</p>
        ) : null}
        <form className="compose" onSubmit={submit}>
          <label className="sr" htmlFor="msg">{t("compose")}</label>
          <input id="msg" ref={input} className="field grow" type="text" placeholder={t("compose")} autoComplete="off" disabled={!chosen} />
          {busy
            ? <button className="primary round" type="submit" aria-label={t("chatStop")}>■</button>
            : <button className="primary round" type="submit" aria-label={t("send")} disabled={!chosen}>↑</button>}
        </form>
      </section>
    </main>
  );
}

function Answer({ message, writing, onAgain }: { message: ChatMessage; writing: boolean; onAgain: (() => void) | null }) {
  const { labelOf } = usePoolView();
  const { t } = useTranslation();
  const note = view.replyNote(message.extra);
  const bits: string[] = [];
  const served = message.extra?.served_by;
  if (message.stopped) bits.push(t("chatStopped"));
  if (message.extra?.cutShort) bits.push(t("cutShort"));
  if (served?.layers?.length) bits.push(served.layers.map((r) => `${r.device} ${r.first}–${r.last}`).join(" · "));
  if (served?.carries) bits.push(t("handedOver"));
  const loadMs = message.extra?.served_by?.load_ms ?? message.extra?.load_ms;
  // A load too short to notice is not worth a word; a short one keeps its tenth of a second.
  if (loadMs && loadMs >= 300) bits.push(t("loadWaited", { s: loadMs < 10000 ? (loadMs / 1000).toFixed(1) : Math.round(loadMs / 1000) }));
  if (message.perSecond) bits.push(t("tokensPerSecond", { n: Math.round(message.perSecond) }));
  if (note.greedy) bits.push(t("greedy"));
  if (note.seed !== null) bits.push(t("seedNote", { seed: note.seed }));
  if (note.interrupted) bits.push(note.interrupted.kind === "held" ? t("interruptedHeld", { list: note.interrupted.machines.map((m) => labelOf(m.machine)).join(t("listSep")) }) : t("interruptedOffline"));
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
        : parts.answer ? <Suspense fallback={<p>{parts.answer}</p>}><Markdown text={parts.answer} /></Suspense>
        : parts.thinking === null && writing ? <p /> : null}
      {bits.length || (!writing && (parts.answer || onAgain)) ? (
        <div className="answer-foot">
          {bits.length ? <span className="muted small">{bits.join(" · ")}</span> : null}
          {!writing ? (
            <span className="acts">
              {canCopy && parts.answer ? <CopyButton text={parts.answer} className="link small" /> : null}
              {onAgain ? <button type="button" className="link small" onClick={onAgain}>{t("answerAgain")}</button> : null}
            </span>
          ) : null}
        </div>
      ) : null}
    </article>
  );
}
