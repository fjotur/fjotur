import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useApi, useAct, usePoolView } from "../data";
import { CopyButton } from "../parts";
import { Download, Icon, Network, SquareTerminal } from "../icons";

export function AddDevice() {
  const { t, i18n } = useTranslation();
  const api = useApi();
  const act = useAct();
  const { machines, status } = usePoolView();
  const [name, setName] = useState("");
  const [invite, setInvite] = useState<{ name: string; invite: string; expires_at: number } | null>(null);
  const joined = invite && machines.some((m) => m.name === invite.name && m.state !== "offline");
  const create = async () => {
    const v = name.trim();
    if (!v) return;
    const made = await act(() => api.invite(v));
    if (made) setInvite({ name: v, invite: made.invite, expires_at: made.expires_at });
  };
  return (
    <main className="page split">
      <section className="stack grow">
        <h1>{t("addTitle")}</h1>
        <ol className="steps">
          <li><span className="step-mark" aria-hidden="true"><Icon of={Download} /></span><strong>{t("step1")}</strong></li>
          <li><span className="step-mark" aria-hidden="true"><Icon of={Network} /></span><strong>{t(status?.pool_network === "tailnet" ? "step2Tailnet" : "step2")}</strong></li>
          <li>
            <span className="step-mark" aria-hidden="true"><Icon of={SquareTerminal} /></span>
            <strong>{t("step3")}</strong>
            {invite ? (
              <div className="stack">
                <div className="row"><code>{invite.invite}</code><CopyButton text={invite.invite} icon /></div>
                <span className="muted small">{t("expires", { time: new Date(invite.expires_at * 1000).toLocaleString(i18n.language) })}</span>
              </div>
            ) : (
              <div className="row">
                <label className="sr" htmlFor="devname">{t("deviceName")}</label>
                <input id="devname" className="field" value={name} placeholder="macbook" onChange={(e) => setName(e.target.value)} />
                <button className="primary" onClick={create}>{t("createInvite")}</button>
              </div>
            )}
          </li>
        </ol>
      </section>
      <aside className="stack" aria-live="polite">
        {invite ? (joined ? (
          <div className="stack">
            <span className="key-text">{t("joined", { name: invite.name })}</span>
            <a className="button primary" href="#/overview">{t("backOverview")}</a>
          </div>
        ) : <span className="muted">{t("waitingJoin")}</span>) : null}
      </aside>
    </main>
  );
}
