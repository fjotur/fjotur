// Sharing to the device catalog: run the standard test, show everything that would be shared, and let the person
// send it themselves. The page never sends it anywhere.
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { ApiError } from "../api";
import { useApi } from "../data";
import type { CatalogReport } from "../host";
import { CopyButton } from "../parts";
import { shareText, shareUrl } from "../share";

const KNOWN = ["no_standard_model", "yielded", "timeout", "not_allowed", "not_driver"];

export function Share() {
  const { t } = useTranslation();
  const api = useApi();
  const [report, setReport] = useState<CatalogReport | null>(null);
  const [running, setRunning] = useState(false);
  const [failed, setFailed] = useState<{ code: string; next: string } | null>(null);
  const [nickname, setNickname] = useState("");
  const run = async () => {
    setRunning(true);
    setFailed(null);
    try {
      setReport(await api.catalogReport());
    } catch (e) {
      const code = e instanceof ApiError ? e.code : "unknown";
      const next = e instanceof ApiError && typeof e.data.next === "string" ? e.data.next : "";
      setFailed({ code: KNOWN.includes(code) ? code : "unknown", next: next || (e as Error).message });
    } finally {
      setRunning(false);
    }
  };
  const text = report ? shareText(report, nickname) : "";
  const url = report ? shareUrl(report, nickname) : null;
  return (
    <main className="page">
      <section className="stack">
        <h1>{t("share.title")}</h1>
        {!report ? (
          <div className="row">
            <button className="primary" onClick={run} disabled={running}>{running ? t("share.running") : t("share.run")}</button>
          </div>
        ) : null}
        {failed ? <p role="alert">{t(`share.err.${failed.code}`)}{failed.next ? ` ${failed.next}` : ""}</p> : null}
      </section>
      {report ? (
        <section className="stack">
          <h2>{t("share.previewTitle")}</h2>
          <pre className="report">{text}</pre>
          <div className="row">
            <label htmlFor="nick">{t("share.nickname")}</label>
            <input id="nick" className="field" value={nickname} maxLength={40} onChange={(e) => setNickname(e.target.value)} />
          </div>
          <div className="row">
            {url ? <a className="button primary" href={url} target="_blank" rel="noopener">{t("share.toGithub")}</a> : null}
            <CopyButton text={text} className={url ? "small-button" : "primary"} />
          </div>
          {url ? <p className="muted small">{t("share.public")}</p> : null}
        </section>
      ) : null}
    </main>
  );
}
