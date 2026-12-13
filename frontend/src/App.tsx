// The frame: the header, a banner when the host cannot be reached, and whichever screen the address names.
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { ApiError } from "./api";
import { useBatches, useNotice, usePoolView, useRecord, useUsage } from "./data";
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
import { Mark } from "./parts";
import { asksUsage } from "./view";

const SCREENS = { overview: Overview, models: Models, chat: Chat, api: ApiAccess, add: AddDevice, device: Device, share: Share, usage: UsageScreen, record: RecordScreen, "batch-new": BatchNew, batch: BatchDetail, work: Work } as const;
type ScreenId = keyof typeof SCREENS;
const NAV: [ScreenId, string][] = [["overview", "navOverview"], ["work", "navWork"], ["models", "navModels"], ["chat", "navChat"], ["record", "navRecord"], ["api", "navApi"], ["device", "navDevice"]];

function currentScreen(): ScreenId {
  const id = location.hash.replace(/^#\/?/, "").split("?")[0];
  return (id in SCREENS ? id : "overview") as ScreenId;
}

export function App() {
  const { t, i18n } = useTranslation();
  const [screen, setScreen] = useState<ScreenId>(currentScreen());
  const { error, status } = usePoolView();
  const { notice, setNotice } = useNotice();
  const { usage } = useUsage();
  // A host that keeps no record has no record screen; one that keeps it elsewhere, or cannot read it, says so there.
  const { record, error: recordError } = useRecord();
  // A host that takes no batches has no work screen.
  const { batches } = useBatches();
  const hasRecord = record !== null || (recordError instanceof ApiError && !["unreachable", "not_allowed"].includes(recordError.code));
  // A restart is over once a host started after it was asked writes its status (the old one writes until it stops).
  useEffect(() => {
    if (notice?.key === "restarting" && notice.since && status && status.at > notice.since + 10 && (status.age_s ?? 0) < 5) setNotice(null);
  }, [notice, status, setNotice]);
  useEffect(() => {
    const onHash = () => setScreen(currentScreen());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const changeLanguage = (lang: string) => {
    i18n.changeLanguage(lang);
    localStorage.setItem("fjotur.lang", lang);
    document.documentElement.lang = lang;
  };
  const Screen = SCREENS[screen];
  const unreachable = error instanceof ApiError && error.code === "unreachable";
  return (
    <>
      <header className="top">
        <a className="brand" href="#/overview"><Mark />Fjotur</a>
        <nav aria-label="main">
          {NAV.filter(([id]) => (id !== "record" || hasRecord) && (id !== "work" || batches !== null)).map(([id, key]) => (
            <a key={id} href={`#/${id}`} aria-current={screen === id || (id === "work" && (screen === "batch" || screen === "batch-new")) ? "page" : undefined}>{t(key)}</a>
          ))}
        </nav>
        <label className="sr" htmlFor="lang">{t("language")}</label>
        <select id="lang" value={i18n.language} onChange={(e) => changeLanguage(e.target.value)}>
          {LANGS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </header>
      {error ? <p className="banner" role="alert">{unreachable ? t("offlineHost") : t("errorGeneric", { msg: (error as Error).message })}</p> : null}
      {notice ? <p className="banner" role="status">{t(notice.key, notice.vars ?? {})}</p> : null}
      {usage && asksUsage(usage) ? <UsageAsk usage={usage} /> : <Screen />}
    </>
  );
}
