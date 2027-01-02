// Every batch handed to the pool, from the page or from a script, newest first; a row opens its own page.
import { useState } from "react";
import { BATCH_ICONS, Icon, Plus } from "../icons";
import { useTranslation } from "react-i18next";
import { useBatches, usePoolView } from "../data";
import type { Batch } from "../host";
import * as view from "../view";
import { batchLine } from "./BatchDetail";

type Filter = "all" | "active" | "done" | "failed";

function matches(b: Batch, f: Filter): boolean {
  const v = view.batchView(b);
  if (f === "active") return v.active;
  if (f === "done") return !v.active && v.failed === 0 && b.state !== "cancelled";
  if (f === "failed") return v.failed > 0 || b.state === "done_with_failures";
  return true;
}

export function Work() {
  const { t, i18n } = useTranslation();
  const { batches } = useBatches();
  const { isDriver } = usePoolView();
  const [filter, setFilter] = useState<Filter>("all");
  // A batch that redoes some pieces of another is folded into that one, so it is not a row of its own.
  const list = Array.isArray(batches) ? batches : [];
  const continuing = new Set(list.flatMap((b) => b.continued_by ?? []));
  const all = list.filter((b) => !b.trial && !continuing.has(b.id));
  const shown = all.filter((b) => matches(b, filter));
  const when = (at: number) => new Date(at * 1000).toLocaleString(i18n.language, { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
  return (
    <main className="page work">
      <section className="stack">
        <div className="row spread">
          <h1>{t("navWork")}</h1>
          {isDriver ? <a className="button primary" href="#/batch-new"><Icon of={Plus} />{t("batch.new")}</a> : null}
        </div>
        {all.length ? (
          <div className="chips" role="radiogroup" aria-label={t("work.filter")}>
            {(["all", "active", "done", "failed"] as const).map((f) => (
              <button key={f} type="button" role="radio" aria-checked={filter === f} className={`chip${filter === f ? " on" : ""}`} onClick={() => setFilter(f)}>{t(`work.${f}`)}</button>
            ))}
          </div>
        ) : null}
      </section>
      {all.length ? (
        <section className="doing">
          {shown.length ? null : <p className="muted">{t("work.none")}</p>}
          {shown.map((b) => {
            const v = view.batchView(b);
            const shownCount = v.total - v.unusable || 1;
            return (
              <a className="job" key={b.id} href={`#/batch?id=${encodeURIComponent(b.id)}`}>
                <span className="name">{v.title}</span>
                <span className={`small right state ${b.state === "running" && !v.held.length ? "computing" : ""}`}>{BATCH_ICONS[b.state] ? <Icon of={BATCH_ICONS[b.state]} /> : null}{t(`batch.state.${b.state}`)}</span>
                <span className="bar" aria-hidden="true"><i className="done" style={{ width: `${(v.done / shownCount) * 100}%` }} /><i className="failed" style={{ width: `${(v.failed / shownCount) * 100}%` }} /></span>
                <span className="small muted line">{[batchLine(t, v), view.isCommand(b) ? t("batch.command") : view.shortName(b.model), t(`batch.source.${view.isCommand(b) ? "terminal" : b.source ?? "web"}`), when(b.created_at)].join(" · ")}</span>
              </a>
            );
          })}
        </section>
      ) : (
        <p className="muted">{t("work.empty")}</p>
      )}
    </main>
  );
}
