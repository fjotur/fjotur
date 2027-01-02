// Taking the pool's record along to a new first computer: saved here as a file, and put back there once it was looked at.
// Someone else may have made the file, so what it says is shown as words and goes nowhere else.
import { useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { ApiError } from "../api";
import { useAct, useApi } from "../data";
import type { RecordLook } from "../host";
import { monthsKept } from "../rings";
import { dated, saveFile } from "../saveFile";
import { howLong } from "./PoolCard";

const LARGEST = 1 << 20; // the host takes no larger file

type At = { at: "rest"; says: string | null } | { at: "saving" } | { at: "looking"; file: string; look: RecordLook };

export function Backup({ kept, saved }: { kept: boolean; saved: string | null }) {
  const { t, i18n } = useTranslation();
  const api = useApi();
  const act = useAct();
  const client = useQueryClient();
  const chooser = useRef<HTMLInputElement>(null);
  const [now, setNow] = useState<At>({ at: "rest", says: null });
  const [busy, setBusy] = useState(false);
  const during = async (work: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    await work();
    setBusy(false);
  };
  // A file that cannot be used is said here; anything else, as for whatever else the page asks for.
  const withFile = async <T,>(work: () => Promise<T>): Promise<T | null> => {
    try {
      return await work();
    } catch (e) {
      const bad = e instanceof ApiError && (e.code === "bad_backup" || e.status === 413);
      setNow({ at: "rest", says: bad ? "backup.bad" : null });
      if (!bad) await act(() => Promise.reject(e));
      return null;
    }
  };
  const chosen = (file: File) => during(async () => {
    if (file.size > LARGEST) return setNow({ at: "rest", says: "backup.bad" });
    const words = await file.text();
    const look = await withFile(() => api.lookAtBackup(words));
    if (look) setNow(look.adds ? { at: "looking", file: words, look } : { at: "rest", says: "backup.already" });
  });
  const putBack = (file: string) => during(async () => {
    if (!(await withFile(() => api.putBackup(file)))) return;
    await client.invalidateQueries({ queryKey: ["record"] });
    setNow({ at: "rest", says: "backup.done" });
  });
  const save = () => during(async () => {
    const file = await act(() => api.recordBackup());
    if (file === null) return;
    saveFile(new Blob([file], { type: "application/json" }), dated("record", "json"));
    await client.invalidateQueries({ queryKey: ["record", "card"] }); // which says when it was
    setNow({ at: "rest", says: null });
  });
  const month = saved && new Intl.DateTimeFormat(i18n.language, { year: "numeric", month: "long" }).format(new Date(Number(saved.slice(0, 4)), Number(saved.slice(5)) - 1, 1));
  const cancel = <button type="button" disabled={busy} onClick={() => setNow({ at: "rest", says: null })}>{t("cancel")}</button>;
  return (
    <section className="stack backup">
      <h2>{t("backup.title")}</h2>
      {now.at === "saving" ? (
        <>
          <p>{t("backup.saveNote")}</p>
          <div className="row"><button type="button" className="primary" disabled={busy} onClick={save}>{t("backup.saveDo")}</button>{cancel}</div>
        </>
      ) : now.at === "looking" ? (
        <>
          <Look look={now.look} />
          <div className="row"><button type="button" className="primary" disabled={busy} onClick={() => putBack(now.file)}>{t("backup.putDo")}</button>{cancel}</div>
        </>
      ) : (
        <>
          {now.says ? <p role="status">{t(now.says)}</p> : null}
          <div className="row">
            {kept ? <button type="button" onClick={() => setNow({ at: "saving" })}>{t("backup.save")}</button> : null}
            {kept && month ? <span className="muted small">{t("backup.last", { month })}</span> : null}
            <button type="button" disabled={busy} onClick={() => chooser.current?.click()}>{t("backup.putBack")}</button>
            <input ref={chooser} type="file" accept=".json,application/json" hidden aria-label={t("backup.putBack")}
              onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void chosen(file); }} />
          </div>
        </>
      )}
    </section>
  );
}

// The file by itself, and the record here with it: what is pressed for is seen first.
export function Look({ look }: { look: RecordLook }) {
  const { t, i18n } = useTranslation();
  const sides = [look.found, look.after];
  const rows: [string, (side: RecordLook["found"]) => string][] = [
    ["backup.name", (s) => s.card.name ?? t("card.unnamed")],
    ["card.kept", (s) => (s.card.months.length ? howLong(t, monthsKept(s.card)) : "—")],
    ["backup.milestones", (s) => s.level.reached.toLocaleString(i18n.language)],
    ["backup.level", (s) => t("record.levelN", { n: s.level.level })],
  ];
  return (
    <>
      <table className="look">
        <thead><tr><td /><th scope="col">{t("backup.found")}</th><th scope="col">{t("backup.after")}</th></tr></thead>
        <tbody>{rows.map(([key, said]) => <tr key={key}><th scope="row">{t(key)}</th>{sides.map((s, i) => <td key={i}>{said(s)}</td>)}</tr>)}</tbody>
      </table>
      <p className="muted small">{t("backup.saved")} {new Intl.DateTimeFormat(i18n.language, { dateStyle: "long" }).format(new Date(look.saved_at * 1000))}</p>
    </>
  );
}
