// The frame: the header, a banner when the host cannot be reached, and whichever screen the address names.
import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { ApiError } from "./api";
import { useBatches, useEndpoint, useNotice, usePoolView, useRecord, useSetup, useUsage } from "./data";
import { LANGS } from "./i18n";
import { Overview } from "./pages/Overview";
import { Models } from "./pages/Models";
import { Chat } from "./pages/Chat";
import { ApiAccess } from "./pages/ApiAccess";
import { AddDevice } from "./pages/AddDevice";
import { Device } from "./pages/Device";
import { Share } from "./pages/Share";
import { UsageAsk, UsageScreen } from "./pages/Usage";
import { RecordScreen } from "./pages/Record";
import { BatchNew } from "./pages/BatchNew";
import { BatchDetail } from "./pages/BatchDetail";
import { Work } from "./pages/Work";
import { Setup } from "./pages/Setup";
import { Boundary, Broke } from "./Boundary";
import { Mark } from "./parts";
import { Icon, SCREEN_ICONS, THEME_ICONS } from "./icons";
import { applyTheme, keepTheme, nextTheme, savedTheme, type Theme } from "./theme";
import { asksUsage } from "./view";

const SCREENS = { overview: Overview, models: Models, chat: Chat, api: ApiAccess, add: AddDevice, device: Device, share: Share, usage: UsageScreen, record: RecordScreen, "batch-new": BatchNew, batch: BatchDetail, work: Work } as const;
type ScreenId = keyof typeof SCREENS;
const NAV: [ScreenId, string][] = [["overview", "navOverview"], ["work", "navWork"], ["models", "navModels"], ["chat", "navChat"], ["record", "navRecord"], ["api", "navApi"], ["device", "navDevice"]];

const WAIT_MS = 1500;

function currentScreen(): ScreenId {
  const id = location.hash.replace(/^#\/?/, "").split("?")[0];
  return (id in SCREENS ? id : "overview") as ScreenId;
}

export function App() {
  const { t, i18n } = useTranslation();
  const [screen, setScreen] = useState<ScreenId>(currentScreen());
  const { error, status, loading: statusLoading } = usePoolView();
  const { notice, setNotice } = useNotice();
  const { usage, loading: usageLoading } = useUsage();
  // A host that keeps no record has no record screen; one that keeps it elsewhere, or cannot read it, says so there.
  const { record, error: recordError, loading: recordLoading } = useRecord();
  // A host that takes no batches has no work screen.
  const { batches, loading: batchesLoading } = useBatches();
  // The API screen draws the entry and key at its top; without them it would be drawn short and then grow.
  const { loading: endpointLoading } = useEndpoint(screen === "api");
  // A machine with no pool yet shows only the screen that makes one; once it is made, every report is read afresh.
  const { setup, loading: setupLoading, error: setupError } = useSetup();
  const settingUp = setup?.stage === "no_pool" || setup?.stage === "creating";
  const client = useQueryClient();
  const wasSettingUp = useRef(false);
  const arrived = useRef(false); // from the screen that made the pool, whose heading had the focus and is gone
  useEffect(() => {
    // A pool just made opens on chat, where the model it was made with can be tried at once.
    if (wasSettingUp.current && !settingUp) {
      location.hash = "#/chat";
      arrived.current = true;
      client.invalidateQueries();
    }
    wasSettingUp.current = settingUp;
  }, [settingUp, client]);
  // The page is drawn once what decides its frame is known (which screens there are, whether to ask about usage), so a
  // reload does not draw a half page and then redraw it; a host slower than WAIT_MS gets the page as it stands.
  const [waited, setWaited] = useState(false);
  useEffect(() => {
    const id = setTimeout(() => setWaited(true), WAIT_MS);
    return () => clearTimeout(id);
  }, []);
  const settled = !setupLoading && (settingUp || (!statusLoading && !usageLoading && !recordLoading && !batchesLoading && !(screen === "api" && endpointLoading)));
  const hasRecord = record !== null || (recordError instanceof ApiError && !["unreachable", "not_allowed"].includes(recordError.code));
  // Whoever listens hears where they are: the new screen's heading, or the chat's field, which has none above it.
  useEffect(() => {
    if (!arrived.current || !settled || settingUp || screen !== "chat") return;
    arrived.current = false;
    if (document.activeElement && document.activeElement !== document.body) return;
    const at = document.querySelector<HTMLElement>(".main h1, .main #msg:enabled");
    if (at?.tagName === "H1") at.tabIndex = -1;
    at?.focus({ preventScroll: true });
  });
  // A restart is over once a host started after it was asked writes its status (the old one writes until it stops).
  useEffect(() => {
    if ((notice?.key === "restarting" || notice?.key === "unreachable") && notice.since && status && status.at > notice.since + 10 && (status.age_s ?? 0) < 5) setNotice(null);
  }, [notice, status, setNotice]);
  useEffect(() => {
    const onHash = () => setScreen(currentScreen());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const [theme, setTheme] = useState<Theme>(() => (document.documentElement.dataset.theme as Theme | undefined) ?? savedTheme(localStorage));
  const turnTheme = () => {
    const next = nextTheme(theme);
    applyTheme(document.documentElement, next);
    keepTheme(localStorage, next);
    setTheme(next);
  };
  const changeLanguage = (lang: string) => {
    i18n.changeLanguage(lang);
    localStorage.setItem("fjotur.lang", lang);
    document.documentElement.lang = lang;
  };
  const Screen = SCREENS[screen];
  const unreachable = error instanceof ApiError && error.code === "unreachable";
  // On a phone the screens are one row that scrolls sideways; keep the one shown in view. Only the row moves: the page
  // may have been scrolled already, by the person or by the screen itself.
  useEffect(() => {
    const link = document.querySelector('.side nav a[aria-current="page"]');
    const row = link?.closest("nav");
    if (!link || !row) return;
    const [at, seen] = [link.getBoundingClientRect(), row.getBoundingClientRect()];
    row.scrollLeft += Math.min(0, at.left - seen.left) + Math.max(0, at.right - seen.right);
  }, [screen, settled, waited]);
  if (!settled && !waited) return null;
  const languages = (
    <div className="prefs">
      <label className="sr" htmlFor="lang">{t("language")}</label>
      <select id="lang" value={i18n.language} onChange={(e) => changeLanguage(e.target.value)}>
        {LANGS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
      </select>
      <button type="button" className="theme icon-only" onClick={turnTheme} aria-label={t(`theme.${theme}`)} title={t(`theme.${theme}`)}>
        <Icon of={THEME_ICONS[theme]} />
      </button>
    </div>
  );
  // Not opened by its owner's `fjotur open` or icon, or not since the token changed: the host tells this page nothing.
  if (error instanceof ApiError && error.code === "bad_token") {
    return (
      <>
        <header className="top"><span className="brand"><Mark />Fjotur</span>{languages}</header>
        <p className="banner" role="alert">{error.message}</p>
      </>
    );
  }
  if (settingUp) {
    // What is on the screen is the last the host said. Out of reach it may only be starting again, which the screen itself says.
    const refused = setupError && !(setupError instanceof ApiError && setupError.code === "unreachable") ? setupError as Error : null;
    return (
      <>
        <header className="top"><span className="brand"><Mark />Fjotur</span>{languages}</header>
        {refused ? <p className="banner" role="alert">{t("errorGeneric", { msg: refused.message })}</p> : null}
        {/* A machine in a pool, one being made too, has its own screen: where its memory is set, whatever became of this one. */}
        <Boundary instead={<Boundary instead={<Broke />}><Device /></Boundary>}><Setup /></Boundary>
      </>
    );
  }
  return (
    <div className="shell">
      <header className="side">
        <a className="brand" href="#/overview"><Mark />Fjotur</a>
        <nav aria-label="main">
          {NAV.filter(([id]) => (id !== "record" || hasRecord) && (id !== "work" || batches !== null)).map(([id, key]) => (
            <a key={id} href={`#/${id}`} aria-current={screen === id || (id === "work" && (screen === "batch" || screen === "batch-new")) ? "page" : undefined}>
              <Icon of={SCREEN_ICONS[id]} /><span>{t(key)}</span>
            </a>
          ))}
        </nav>
        <div className="side-foot">{languages}</div>
      </header>
      <div className="main">
        {error ? <p className="banner" role="alert">{unreachable ? t("offlineHost") : t("errorGeneric", { msg: (error as Error).message })}</p> : null}
        {notice ? <p className="banner" role="status">{t(notice.key, notice.vars ?? {})}</p> : null}
        {usage && asksUsage(usage) ? <UsageAsk usage={usage} /> : <Boundary key={screen} instead={<Broke />}><Screen /></Boundary>}
      </div>
    </div>
  );
}
