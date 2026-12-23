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
}

const VERSION = 1;
export const MOST_CHATS = 50;

// Newest first, at most MOST_CHATS.
export function trimmed(chats: Conversation[]): Conversation[] {
  return [...chats].sort((a, b) => b.at - a.at).slice(0, MOST_CHATS);
}

// Conversations in a Storage (localStorage) under one key, with the shape's version beside them. A shape it does not
// know is read as no conversations, not as an error. When the storage is full, the oldest are dropped until the rest
// fit; if not even one fits, nothing is kept rather than failing the page.
export function storageChats(storage: Storage, key = "fjotur.chats"): ChatStore {
  return {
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
