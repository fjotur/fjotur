// The page's conversations, kept where main.tsx says: the browser's storage for the real page, memory for ?mock.
// Nothing here knows React; the chat's state (chatState.tsx) reads and writes through a ChatStore.
import type { ReplyExtra } from "./host";

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  reasoning?: string; // thinking the host sent apart from the answer
  thinkFrom?: number; // ms: when the thinking began, and when the answer began after it
  thinkTo?: number;
  perSecond?: number | null;
  extra?: ReplyExtra;
  stopped?: boolean; // stopped by the person before it ended
  broken?: boolean; // broken off after something was written, by nobody's wish
  faulted?: boolean; // the same, where the pool said that computing it failed: no connection was lost
  failed?: Failure; // why there is no answer: shown in its place, never sent back to the model
}

// Why a reply failed, in the page's words: a key and what fills it.
export interface Failure {
  key: string;
  vars?: Record<string, unknown>;
}

export interface Conversation {
  id: string;
  model: string;
  at: number; // ms: last written, newest first
  messages: ChatMessage[];
}

export interface ChatStore {
  load(): Conversation[];
  save(chats: Conversation[]): void;
  watch?(changed: () => void): () => void; // told when another tab of the page saved; gives what ends it
}

const VERSION = 1;
export const MOST_CHATS = 50;

// Newest first, at most MOST_CHATS.
export function trimmed(chats: Conversation[]): Conversation[] {
  return [...chats].sort((a, b) => b.at - a.at).slice(0, MOST_CHATS);
}

// A conversation whose last reply was being written as it was deleted: what there was of it, as one stopped.
export function asStopped(chat: Conversation): Conversation {
  const last = chat.messages.at(-1);
  return last?.role === "assistant" ? { ...chat, messages: [...chat.messages.slice(0, -1), { ...last, stopped: true }] } : chat;
}

// The list as it is drawn: one just deleted keeps its place, to be had back from there.
export function listed(chats: Conversation[], deleted: Conversation[]): { chat: Conversation; deleted: boolean }[] {
  const gone = deleted.filter((d) => !chats.some((c) => c.id === d.id));
  return [...chats.map((chat) => ({ chat, deleted: false })), ...gone.map((chat) => ({ chat, deleted: true }))].sort((a, b) => b.chat.at - a.chat.at);
}

// What one tab knows of the conversations kept, which every open tab of the page shares.
export interface Known {
  stored: ReadonlySet<string>; // seen in the store when it was last read
  changed: ReadonlySet<string>; // changed by this tab, and not saved yet
  removed: ReadonlySet<string>; // removed by this tab, and not taken out of the store yet
}

// Whether another tab removed a conversation: it was in the store and is not now. One this tab has changed since may
// also have been the oldest of a full list, so there it is kept.
export function removedElsewhere(id: string, latest: Conversation[], known: Known): boolean {
  return known.stored.has(id) && !latest.some((c) => c.id === id) && !(known.changed.has(id) && latest.length >= MOST_CHATS);
}

// The conversations a tab shows once it has read the store anew: its own changes, everything else as the store has it.
export function joined(mine: Conversation[], latest: Conversation[], known: Known): Conversation[] {
  const there = new Map(latest.map((c) => [c.id, c]));
  const kept = mine.filter((c) => !known.removed.has(c.id) && !removedElsewhere(c.id, latest, known))
    .map((c) => (known.changed.has(c.id) ? c : there.get(c.id) ?? c));
  const ids = new Set(mine.map((c) => c.id));
  return trimmed([...kept, ...latest.filter((c) => !ids.has(c.id) && !known.removed.has(c.id))]);
}

// What a tab writes: the store as it is now, with only this tab's own changes made to it.
export function toSave(mine: Conversation[], latest: Conversation[], known: Known): Conversation[] {
  const changed = mine.filter((c) => known.changed.has(c.id) && !known.removed.has(c.id) && !removedElsewhere(c.id, latest, known));
  const ids = new Set(changed.map((c) => c.id));
  return trimmed([...changed, ...latest.filter((c) => !ids.has(c.id) && !known.removed.has(c.id))]);
}

// Conversations in a Storage (localStorage) under one key, with the shape's version beside them. A shape it does not
// know is read as no conversations, not as an error. When the storage is full, the oldest are dropped until the rest
// fit; if not even one fits, nothing is kept rather than failing the page.
// `tabs` is where the browser says that another tab wrote (its window).
export function storageChats(storage: Storage, key = "fjotur.chats", tabs: EventTarget | null = null): ChatStore {
  return {
    watch(changed) {
      const heard = (e: Event) => {
        const wrote = (e as StorageEvent).key;
        if (wrote === key || wrote === null) changed(); // null: all of it was cleared
      };
      tabs?.addEventListener("storage", heard);
      return () => tabs?.removeEventListener("storage", heard);
    },
    load() {
      try {
        const kept = JSON.parse(storage.getItem(key) || "null");
        return kept?.v === VERSION && Array.isArray(kept.chats) ? trimmed(kept.chats) : [];
      } catch {
        return [];
      }
    },
    save(chats) {
      let left = trimmed(chats);
      for (;;) {
        try {
          if (left.length) storage.setItem(key, JSON.stringify({ v: VERSION, chats: left }));
          else storage.removeItem(key);
          return;
        } catch {
          if (!left.length) return;
          left = left.slice(0, -1);
        }
      }
    },
  };
}

export function memoryChats(start: Conversation[] = []): ChatStore {
  let kept = trimmed(start);
  return {
    load: () => structuredClone(kept),
    save: (chats) => void (kept = structuredClone(trimmed(chats))),
  };
}

// What a conversation is listed as: its first question, on one line.
export function titleOf(chat: Conversation, most = 48): string {
  const first = chat.messages.find((m) => m.role === "user")?.content.replace(/\s+/g, " ").trim() || "";
  return first.length > most ? `${first.slice(0, most - 1)}…` : first;
}

// What goes back to the model: questions and answers only. Thinking, failures and empty answers stay on the page.
export function sentBack(messages: ChatMessage[], answerOf: (m: ChatMessage) => string): { role: string; content: string }[] {
  return messages
    .filter((m) => m.role === "user" || (!m.failed && answerOf(m)))
    .map((m) => ({ role: m.role, content: m.role === "user" ? m.content : answerOf(m) }));
}
