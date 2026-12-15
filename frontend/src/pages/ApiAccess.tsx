import { useState } from "react";
import { Icon, RotateCcw } from "../icons";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { useApi, useAct, useEndpoint, usePoolView } from "../data";
import { CopyButton } from "../parts";
import * as view from "../view";

type Tab = "chat" | "editor" | "coding" | "ollama" | "sdk";
const TABS: Tab[] = ["chat", "editor", "coding", "ollama", "sdk"];
// The coding tools `fjotur connect` sets up and has tried (src/fjotur/connect.py), each with the line that opens it
// afterwards: Codex uses the pool only from the profile connect writes, so its line names it.
const CODING_TOOLS: { tool: string; open: string }[] = [
  { tool: "claude-code", open: "claude" },
  { tool: "opencode", open: "opencode" },
  { tool: "codex", open: "codex --profile fjotur" },
];

export function ApiAccess() {
  const { t } = useTranslation();
  const api = useApi();
  const client = useQueryClient();
  const act = useAct();
  // A link can open a tab: #/api?tab=coding.
  const [tab, setTab] = useState<Tab>(() => {
    const asked = new URLSearchParams(location.hash.split("?")[1] ?? "").get("tab") as Tab | null;
    return asked && TABS.includes(asked) ? asked : "chat";
  });
  const { models } = usePoolView();
  const served = models.find((m) => m.running);
  const modelName = served?.name ?? models[0]?.name ?? "<model>";
  // With one model, connect picks it; with more, the line names the one in use.
  const named = models.length > 1 ? ` --model ${modelName}` : "";
  const commands = CODING_TOOLS.map(({ tool, open }) => [`fjotur connect ${tool} --write --check${named}`, open]);
  const endpoint = useEndpoint();
  const answer = endpoint.endpoint;
  const elsewhere = answer && "elsewhere" in answer ? answer.elsewhere : null;
  const ep = answer && !("elsewhere" in answer) ? answer : null;
  const masked = ep ? (ep.key.length > 8 ? `${ep.key.slice(0, 3)}••••••••${ep.key.slice(-4)}` : ep.key) : "";
  const sample = ep ? {
    chat: `URL    ${ep.url}\nKey    ${masked}\nModel  ${modelName}`,
    editor: `{\n  "baseUrl": "${ep.url}",\n  "apiKey": "${masked}",\n  "model": "${modelName}"\n}`,
    sdk: `from openai import OpenAI\n\nclient = OpenAI(base_url="${ep.url}", api_key="${masked}")`,
    coding: "",
    // Tools made for Ollama take the entry itself, without /v1, and its key in their key field.
    ollama: `URL    ${ep.url.replace(/\/v1\/?$/, "")}\nKey    ${masked}\nModel  ${modelName}:latest`,
  }[tab] : "";
  const regenerate = async () => {
    if (!window.confirm(t("regenConfirm"))) return;
    const next = await act(() => api.newKey());
    if (next) client.setQueryData(["endpoint"], next);
  };
  // The entry listens only on the driver, so another machine has nothing to set up here.
  if (elsewhere) {
    return (
      <main className="page">
        <h1>{t("navApi")}</h1>
        <p className="muted">{t("apiOnDriver", { driver: elsewhere })}</p>
      </main>
    );
  }
  return (
    <main className="page">
      <h1>{t("navApi")}</h1>
      {ep ? (
        <div className="keyvals">
          <span className="muted small">{t("endpoint")}</span>
          <code>{ep.url}</code>
          <CopyButton text={ep.url} icon />
          <span className="muted small">{t("key")}</span>
          <code>{masked}</code>
          <div className="row">
            <CopyButton text={ep.key} icon />
            <button className="small-button" onClick={regenerate}><Icon of={RotateCcw} />{t("regen")}</button>
          </div>
          {served?.context ? (
            <>
              <span className="muted small">{t("ctx.label")}</span>
              <code>{view.contextLabel(served.context)}</code>
              <span />
            </>
          ) : null}
        </div>
      ) : endpoint.error ? <p className="muted">{t("errorGeneric", { msg: (endpoint.error as Error).message })}</p> : null}
      <section className="stack">
        <div className="row">
          <h2>{t("setup")}</h2>
          <div className="tabs" role="tablist">
            {TABS.map((id) => (
              <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? "on" : ""} onClick={() => setTab(id)}>{t(`tab.${id}`)}</button>
            ))}
          </div>
        </div>
        <ol>{t(`steps.${tab}`).split("|").map((s) => <li key={s}>{s}</li>)}</ol>
        {tab === "coding" ? (
          <div className="commands tools">
            {commands.map((lines) => (
              <div className="commands" key={lines[0]}>
                {lines.map((c) => (
                  <div className="command" key={c}>
                    <code>{c}</code>
                    <CopyButton text={c} />
                  </div>
                ))}
              </div>
            ))}
          </div>
        ) : <pre className="code">{sample}</pre>}
      </section>
    </main>
  );
}
