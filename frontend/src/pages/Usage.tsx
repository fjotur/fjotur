// Usage statistics: the question asked before anything is sent, and the screen where the choice is changed and every
// report sent can be read (docs/usage-data.md). Both choices weigh the same: same button, neither chosen beforehand.
import { useTranslation } from "react-i18next";
import { useAct, useApi, useUsage } from "../data";
import type { Usage, UsageReport } from "../host";

function Reports({ reports }: { reports: UsageReport[] }) {
  const { t } = useTranslation();
  return (
    <div className="stack">
      {reports.map((r, i) => (
        <div className="stack tight" key={i}>
          <span className="small">{t(`usage.topic.${r.topic}`)}</span>
          <pre className="report wrap">{JSON.stringify(r.body)}</pre>
        </div>
      ))}
    </div>
  );
}

function Promises() {
  const { t } = useTranslation();
  return (
    <ul className="promises">
      {["content", "number", "address", "totals"].map((k) => <li key={k}>{t(`usage.promise.${k}`)}</li>)}
    </ul>
  );
}

function Choose({ usage }: { usage: Usage }) {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  return (
    <div className="row">
      <button type="button" className="choice" onClick={() => act(() => api.setUsage("share", usage.version))}>{t("usage.share")}</button>
      <button type="button" className="choice" onClick={() => act(() => api.setUsage("no", usage.version))}>{t("usage.dontShare")}</button>
    </div>
  );
}

// Shown in place of the screen until the person answers; leaving without answering sends nothing.
export function UsageAsk({ usage }: { usage: Usage }) {
  const { t } = useTranslation();
  const again = usage.choice !== "unasked";
  return (
    <main className="page narrow">
      <section className="stack">
        <h1>{t(again ? "usage.askAgainTitle" : "usage.askTitle")}</h1>
        <p>{t(again ? "usage.askAgainLead" : "usage.askLead")}</p>
        <Promises />
        <Choose usage={usage} />
        <p className="muted small">{t("usage.later")}</p>
      </section>
      <section className="stack">
        <h2>{t("usage.previewTitle")}</h2>
        <Reports reports={usage.preview} />
      </section>
    </main>
  );
}

export function UsageScreen() {
  const { t } = useTranslation();
  const api = useApi();
  const act = useAct();
  const { usage, loading } = useUsage();
  if (loading) return <main className="page narrow" />;
  if (!usage) {
    return (
      <main className="page narrow">
        <section className="stack">
          <h1>{t("usage.title")}</h1>
          <p className="muted">{t("usage.none")}</p>
        </section>
      </main>
    );
  }
  const sharing = usage.choice === "share";
  return (
    <main className="page narrow">
      <section className="row spread">
        <div className="stack tight">
          <h1>{t("usage.title")}</h1>
          <span className="muted small">{t(sharing ? "usage.nowSharing" : "usage.nowNot")}</span>
        </div>
        {usage.choice === "unasked" ? <Choose usage={usage} /> : (
          <button type="button" onClick={() => act(() => api.setUsage(sharing ? "no" : "share", usage.version))}>
            {t(sharing ? "usage.stop" : "usage.start")}
          </button>
        )}
      </section>
      <section className="stack">
        <Promises />
      </section>
      <section className="stack">
        <h2>{t("usage.sentTitle")}</h2>
        {usage.sent.length ? (
          usage.sent.map((s, i) => (
            <div className="stack tight" key={i}>
              <span className="small">{new Date(s.at * 1000).toLocaleString()} · {t(`usage.topic.${s.report.topic}`)}</span>
              <pre className="report wrap">{JSON.stringify(s.report.body)}</pre>
            </div>
          ))
        ) : <p className="muted small">{t("usage.sentNone")}</p>}
      </section>
      <section className="stack">
        <h2>{t("usage.previewTitle")}</h2>
        <Reports reports={usage.preview} />
      </section>
    </main>
  );
}
