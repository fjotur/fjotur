// The chat's state, above the screens: an answer being written goes on when the person looks at another screen, and
// each answer is written into the conversation it was asked in, whichever one is open meanwhile.
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { ApiError, type Progress } from "./api";
import type { ChatMessage, ChatStore, Conversation, Failure } from "./chats";
import { joined, removedElsewhere, sentBack, toSave, trimmed } from "./chats";
import { useApi } from "./data";
import type { Reading } from "./host";
import * as view from "./view";

// Chat apps sample, so replies read naturally; the integer engine samples with a seed, so any device can write the
// same reply again from it.
const CHAT_TEMPERATURE = 0.7;

export interface Ask {
  model: string;
  thinking?: boolean; // left out, the model's own default
}

interface Writing {
  chatId: string;
  stop: AbortController;
}

// A question the pool turned away because it is busy: asked again by itself at `at` (ms), unless dropped.
export interface Waiting {
  chatId: string;
  history: ChatMessage[];
  ask: Ask;
  at: number;
}

// A message typed while an answer was being written or waited for: sent as soon as that one is over.
export interface Queued {
  chatId: string;
  text: string;
  ask: Ask;
}

const BUSY_RETRY_S = 30; // when a busy pool does not say when to come back

interface ChatState {
  chats: Conversation[];
  openId: string | null; // null: a new conversation, not kept until its first question
  open: Conversation | null;
  writing: Writing | null;
  reading: Reading | null; // how far the prompt has been read, before anything is written
  progress: Progress | null; // the answer being written: its tokens so far and how fast
  waiting: Waiting | null;
  queued: Queued | null;
  dropQueued(): void;
  openChat(id: string | null): void;
  removeChat(id: string): void;
  send(text: string, ask: Ask): void;
  again(ask: Ask): void; // the open conversation's last answer, written anew
  stop(): void; // the answer being written, or the one waited for
}

const Context = createContext<ChatState | null>(null);

const answerOf = (m: ChatMessage) => view.replyParts(m.reasoning || "", m.content).answer;

export function failureOf(err: unknown): Failure {
  if (err instanceof ApiError && err.code === "not_driver") return { key: "chatOnDriver", vars: { driver: String(err.data.driver || "") || "?" } };
  if (err instanceof ApiError && err.code === "not_allowed") return { key: "notAllowed" };
  if (err instanceof ApiError && err.code === "busy") {
    const after = Number(err.data.retry_after);
    return after > 0 ? { key: "chatBusy", vars: { count: Math.ceil(after / 60) } } : { key: "chatBusyLater" };
  }
  // Not served now, or not one the entry knows (its refusal of a model has no code of its own).
  if (err instanceof ApiError && (err.code === "not_served" || err.code === "http_404")) return { key: "chatNotServed" };
  if (err instanceof ApiError && err.code === "unreachable") return { key: "offlineHost" };
  if (err instanceof ApiError && err.code === "driver_unreachable") return { key: "chatNoPool" };
  // The entry behind the page did not answer: it is being started again, or not up yet.
  if (err instanceof ApiError && err.status === 502) return { key: "chatNotReady" };
  // The entry gives this no code of its own; words it no longer writes so are shown as they are.
  const long = (err as Error).message.match(/^the prompt is (\d+) tokens; .* at most (\d+), the prompt and the answer together/);
  if (long) return { key: "chatTooLong", vars: { tokens: Number(long[1]).toLocaleString(), most: Number(long[2]).toLocaleString() } };
  return { key: "errorGeneric", vars: { msg: (err as Error).message } };
}

export function ChatProvider({ store, children, newId = () => crypto.randomUUID(), now = () => Date.now() }: { store: ChatStore; children: ReactNode; newId?: () => string; now?: () => number }) {
  const api = useApi();
  const [chats, setChats] = useState<Conversation[]>(() => store.load());
  const [openId, setOpenId] = useState<string | null>(() => chats[0]?.id ?? null);
  const [writing, setWriting] = useState<Writing | null>(null);
  const [reading, setReading] = useState<Reading | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [waiting, setWaiting] = useState<Waiting | null>(null);
  const [queued, setQueued] = useState<Queued | null>(null);
  const writingRef = useRef<Writing | null>(null);
  const waitingRef = useRef<Waiting | null>(null);
  waitingRef.current = waiting;
  const dropped = useRef(new Set<string>()); // removed while being written: its last words are not kept

  // Other tabs of the page keep their conversations in the same store: this one writes only what it changed itself.
  const stored = useRef<ReadonlySet<string>>(new Set(chats.map((c) => c.id)));
  const changed = useRef(new Set<string>());
  const removed = useRef(new Set<string>());

  // Kept whenever nothing is being written: once when an answer ends or is stopped, not at every word. What is removed
  // is taken out at once.
  useEffect(() => {
    if (!removed.current.size && (writing || !changed.current.size)) return;
    const known = { stored: stored.current, changed: new Set(writing ? [] : changed.current), removed: new Set(removed.current) };
    const latest = store.load();
    store.save(toSave(chats, latest, known));
    const shown = { ...known, changed: new Set(changed.current) };
    setChats((all) => joined(all, latest, shown));
    stored.current = new Set(store.load().map((c) => c.id));
    removed.current.clear();
    if (!writing) changed.current.clear();
  }, [chats, writing, store]);

  // Takes a conversation off this tab, with what is being written or waits to be asked in it.
  const forget = useCallback((id: string) => {
    if (writingRef.current?.chatId === id) {
      dropped.current.add(id);
      writingRef.current.stop.abort();
    }
    if (waitingRef.current?.chatId === id) setWaiting(null);
    setQueued((q) => (q?.chatId === id ? null : q));
    setOpenId((o) => (o === id ? null : o));
  }, []);

  // Another tab saved: its conversations come here, and what it removed goes.
  useEffect(() => store.watch?.(() => {
    const latest = store.load();
    const known = { stored: stored.current, changed: new Set(changed.current), removed: new Set(removed.current) };
    for (const id of known.stored) if (removedElsewhere(id, latest, known)) forget(id);
    setChats((all) => joined(all, latest, known));
    stored.current = new Set(latest.map((c) => c.id));
  }), [store, forget]);

  const put = useCallback((id: string, messages: ChatMessage[], model?: string) => {
    if (dropped.current.has(id)) return;
    changed.current.add(id);
    setChats((all) => {
      const had = all.find((c) => c.id === id);
      const chat: Conversation = { id, model: model ?? had?.model ?? "", at: had?.at ?? now(), messages };
      return trimmed([chat, ...all.filter((c) => c.id !== id)]);
    });
  }, [now]);

  const write = useCallback(async (chatId: string, history: ChatMessage[], ask: Ask) => {
    const stop = new AbortController();
    const w: Writing = { chatId, stop };
    writingRef.current = w;
    setWriting(w);
    changed.current.add(chatId);
    setChats((all) => all.map((c) => (c.id === chatId ? { ...c, at: now() } : c)));
    let written = "";
    let reasoning = "";
    let thinkFrom: number | undefined;
    let thinkTo: number | undefined;
    const reply = (): ChatMessage => ({ role: "assistant", content: written, reasoning, thinkFrom, thinkTo });
    const took = () => {
      const t = now();
      const parts = view.replyParts(reasoning, written);
      if (parts.thinking !== null && thinkFrom === undefined) thinkFrom = t;
      if (parts.thinking !== null && parts.answering && thinkTo === undefined) thinkTo = t;
      if (writingRef.current === w) setReading(null);
      put(chatId, [...history, reply()], ask.model);
    };
    // A reply that ended, or was stopped, while still thinking has thought until then.
    const ended = (m: ChatMessage): ChatMessage => (m.thinkFrom !== undefined && m.thinkTo === undefined ? { ...m, thinkTo: now() } : m);
    put(chatId, [...history, reply()], ask.model);
    try {
      const result = await api.chat({
        model: ask.model,
        temperature: CHAT_TEMPERATURE,
        thinking: ask.thinking,
        messages: sentBack(history, answerOf),
        onToken: (piece) => ((written += piece), took()),
        onThinking: (piece) => ((reasoning += piece), took()),
        onReading: (r) => writingRef.current === w && setReading(r),
        onProgress: (p) => writingRef.current === w && setProgress(p),
        signal: stop.signal,
      });
      put(chatId, [...history, ended({ ...reply(), perSecond: result.stopped ? null : result.perSecond, extra: result.extra, ...(result.stopped ? { stopped: true } : {}) })]);
    } catch (err) {
      // A busy pool, before anything was written: the question stays, and is asked again when the pool says to come back.
      if (err instanceof ApiError && err.code === "busy" && !written && !reasoning && !stop.signal.aborted) {
        const after = Number(err.data.retry_after) > 0 ? Number(err.data.retry_after) : BUSY_RETRY_S;
        put(chatId, history);
        setWaiting({ chatId, history, ask, at: now() + after * 1000 });
      } else
      // Broken off after something was written: what was written stays, and it is said that it broke off.
      put(chatId, [...history, ended({ ...reply(), ...(written || reasoning ? { broken: true } : { failed: failureOf(err) }) })]);
    }
    if (writingRef.current === w) writingRef.current = null;
    setReading(null);
    setProgress(null);
    setWriting((current) => (current === w ? null : current));
  }, [api, now, put]);

  // The question waited for is asked again when its time comes.
  useEffect(() => {
    if (!waiting) return;
    const id = setTimeout(() => {
      setWaiting(null);
      void write(waiting.chatId, waiting.history, waiting.ask);
    }, Math.max(0, waiting.at - now()));
    return () => clearTimeout(id);
  }, [waiting, write, now]);

  // A queued message goes out once nothing is being written or waited for.
  useEffect(() => {
    if (!queued || writing || waiting) return;
    setQueued(null);
    const had = chats.find((c) => c.id === queued.chatId)?.messages ?? [];
    void write(queued.chatId, [...had, { role: "user", content: queued.text }], queued.ask);
  }, [queued, writing, waiting, chats, write]);

  const send = useCallback((text: string, ask: Ask) => {
    if (writingRef.current || waitingRef.current) {
      setQueued({ chatId: writingRef.current?.chatId ?? waitingRef.current!.chatId, text, ask });
      return;
    }
    const id = openId ?? newId();
    if (!openId) setOpenId(id);
    const had = chats.find((c) => c.id === id)?.messages ?? [];
    void write(id, [...had, { role: "user", content: text }], ask);
  }, [chats, openId, newId, write]);

  const again = useCallback((ask: Ask) => {
    if (writingRef.current || waitingRef.current || !openId) return;
    const had = chats.find((c) => c.id === openId)?.messages ?? [];
    const last = had.length - 1;
    if (last < 1 || had[last].role !== "assistant") return;
    void write(openId, had.slice(0, last), ask);
  }, [chats, openId, write]);

  const stop = useCallback(() => {
    const w = waitingRef.current;
    if (w) {
      setWaiting(null);
      put(w.chatId, [...w.history, { role: "assistant", content: "", stopped: true }]);
      return;
    }
    writingRef.current?.stop.abort();
  }, [put]);

  const removeChat = useCallback((id: string) => {
    forget(id);
    removed.current.add(id);
    setChats((all) => all.filter((c) => c.id !== id));
  }, [forget]);

  const state: ChatState = {
    chats,
    openId,
    open: chats.find((c) => c.id === openId) ?? null,
    writing,
    reading,
    progress,
    waiting,
    queued,
    dropQueued: () => setQueued(null),
    openChat: setOpenId,
    removeChat,
    send,
    again,
    stop,
  };
  return <Context.Provider value={state}>{children}</Context.Provider>;
}

export function useChats(): ChatState {
  const state = useContext(Context);
  if (!state) throw new Error("no ChatProvider");
  return state;
}
