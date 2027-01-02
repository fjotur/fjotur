// Where the page is put together: which Api it talks to, where its chats and its Models arrangement are kept and which language it starts in
// are decided here only.
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { hostApi, mockApi, worthRetrying, type Api } from "./api";
import { ApiProvider } from "./data";
import { memoryChats, storageChats } from "./chats";
import { ChatProvider } from "./chatState";
import { ArrangementProvider, memoryArrangement, storageArrangement } from "./arrangement";
import { pickLanguage, startI18n } from "./i18n";
import { lettersHere } from "./letters";
import { App } from "./App";
import { Boundary, Broke } from "./Boundary";
import { applyTheme, savedTheme } from "./theme";
import { keptToken, takeToken, tokenIn } from "./wayIn";
import "./styles.css";

async function start() {
  const query = new URLSearchParams(location.search);
  const useMock = query.has("mock");
  const token = takeToken(location, history, localStorage);
  // An address with a token, put into a tab where the page is open already, changes only its hash: opened anew by it.
  window.addEventListener("hashchange", () => { if (tokenIn(location.hash)) location.reload(); });
  const api: Api = useMock ? await mockApi({ usageChoice: query.get("usage") === "no" ? "no" : "unasked", setup: query.get("setup"), chatBusy: query.has("busy"), chatQueued: query.has("queued"), driverElsewhere: query.get("elsewhere"), apiWhy: query.get("api"), stopped: query.get("stopped"), gone: query.get("gone"), takenOut: query.has("taken"), waits: query.get("waits"), length: query.get("length"), card: query.get("card") ?? undefined, retired: query.get("retired") }) : hostApi({ token, kept: () => keptToken(localStorage), language: () => document.documentElement.lang || "en" });
  // Made-up chats stay in memory, apart from the real ones.
  const chats = useMock ? memoryChats() : storageChats(localStorage, undefined, window);
  const arrangement = useMock ? memoryArrangement() : storageArrangement(localStorage);
  // Before anything is drawn, so a dark page never shows light first. A made-up page may ask for either (?theme=dark).
  const asked = query.get("theme");
  applyTheme(document.documentElement, useMock && (asked === "light" || asked === "dark") ? asked : savedTheme(localStorage));
  const lang = pickLanguage(localStorage.getItem("fjotur.lang"), navigator.language);
  await Promise.all([startI18n(lang), lettersHere(document.fonts, "Geist")]);
  document.documentElement.lang = lang;
  // The host is on this machine: it answers with no network at all.
  const client = new QueryClient({ defaultOptions: { queries: { networkMode: "always", retry: (count, error) => count < 1 && worthRetrying(error), refetchOnWindowFocus: true } } });
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <QueryClientProvider client={client}>
        <ApiProvider api={api}>
          <ChatProvider store={chats}>
            <ArrangementProvider store={arrangement}>
              <Boundary instead={<Broke />}><App /></Boundary>
            </ArrangementProvider>
          </ChatProvider>
        </ApiProvider>
      </QueryClientProvider>
    </StrictMode>,
  );
}

start();
