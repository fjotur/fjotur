// The pool's own record: its level, the kinds of device it has taken in, its badges and when things first happened.
// The host keeps it and works out the level and the badges (docs/progression.md); this screen only draws them. One that
// keeps each month's work has the pool's card at the top, which says the level itself.
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { ApiError } from "../api";
import { useRecord, useRecordCard } from "../data";
import type { BadgeId, DeviceKind, RecordEvent } from "../host";
import { recordView, shortName } from "../view";
import { howLong, PoolCard } from "./PoolCard";
import { Backup } from "./Backup";

const KINDS: DeviceKind[] = ["mac", "nvidia", "cpu"];

// Line icons drawn in 24 with a 1.5 stroke, as the visual rules ask.
const KIND_ICON: Record<DeviceKind, ReactNode> = {
  mac: <path d="M5 6.5h14v9H5zM3 18.5h18" />,
  nvidia: <><path d="M3 7h18v9H3zM6 16v2.5M10 16v2.5" /><circle cx="14.5" cy="11.5" r="2.5" /></>,
  cpu: <path d="M7 3.5h10v17H7zM10 7h4M10 10h4" />,
};

// Each badge's mark: the outline in ink and one stroke in the accent once earned; all of it faint and dashed before.
const MEDAL: Record<BadgeId, { ink: ReactNode; accent: ReactNode }> = {
  combined: { ink: <path d="M18 30h8M30 30h8" />, accent: <path d="M26 30h4" /> },
  three: { ink: <path d="M17 22h8M31 22h8M24 34h8" />, accent: <path d="M25 22h6M28 22v12" /> },
  mac_nvidia: { ink: <><rect x="16" y="22" width="10" height="12" rx="2" /><rect x="30" y="22" width="10" height="12" rx="5" /></>, accent: <path d="M26 28h4" /> },
  big_model: { ink: <path d="M20 36V20M28 36V26M36 36V18" />, accent: <path d="M33 16h6" /> },
  million: { ink: <path d="M18 34l6-8 5 5 9-12" />, accent: <path d="M34 19h4v4" /> },
};

function Medal({ id, earned }: { id: BadgeId; earned: boolean }) {
  const m = MEDAL[id];
  const line = { fill: "none", strokeWidth: 1.5, strokeLinecap: "round", strokeLinejoin: "round" } as const;
  return (
    <svg className="medal" viewBox="0 0 56 56" aria-hidden="true">
      <circle cx="28" cy="28" r="26" {...line} stroke={earned ? "var(--ink)" : "var(--line)"} strokeDasharray={earned ? undefined : "3 4"} />
      <g {...line} stroke={earned ? "var(--ink)" : "var(--line)"}>{m.ink}</g>
      <g {...line} stroke={earned ? "var(--accent)" : "var(--line)"}>{m.accent}</g>
    </svg>
  );
}

function Ring({ level, progress }: { level: number; progress: number }) {
  const { t } = useTranslation();
  const length = 2 * Math.PI * 72;
  return (
    <svg className="ring" viewBox="0 0 160 160" role="img" aria-label={t("record.levelN", { n: level })}>
      <circle cx="80" cy="80" r="72" fill="none" stroke="var(--off)" strokeWidth="8" />
      {progress > 0 ? (
        <circle cx="80" cy="80" r="72" fill="none" stroke="var(--ink)" strokeWidth="8" strokeLinecap="round"
          strokeDasharray={`${length * progress} ${length}`} transform="rotate(-90 80 80)" />
      ) : null}
      <text x="80" y="78" textAnchor="middle" className="ring-n">{level}</text>
      <text x="80" y="106" textAnchor="middle" className="ring-unit">{t("record.levelUnit")}</text>
    </svg>
  );
}

function eventText(t: TFunction, e: RecordEvent): { main: string; more: string[] } {
  switch (e.code) {
    case "installed":
      return { main: t("record.event.installed"), more: [] };
    case "machine_joined":
      // A kind this page does not know yet (a newer host) is still a computer the pool took in.
      return { main: t(`record.event.joined.${KINDS.includes(e.kind) ? e.kind : "cpu"}`), more: [] };
    case "machine_left":
      return { main: t(`record.event.left.${KINDS.includes(e.kind) ? e.kind : "cpu"}`), more: e.months ? [t("record.stayed", { long: howLong(t, e.months) })] : [] };
    case "model_first":
      return { main: t("record.event.modelFirst", { model: shortName(e.model) }), more: e.machines > 1 ? [t("record.together", { n: e.machines })] : [] };
    case "badge": {
      const more = [];
      if (e.model) more.push(shortName(e.model));
      if (e.machines && e.machines > 1) more.push(t("record.together", { n: e.machines }));
      if (e.write_per_s) more.push(t("tokensPerSecond", { n: e.write_per_s.toFixed(1) }));
      return { main: t("record.event.badge", { name: t(`record.badge.${e.badge}.name`) }), more };
    }
  }
}

export function RecordScreen() {
  const { t, i18n } = useTranslation();
  const { record: answer, error } = useRecord();
  const { card, loading: cardLoading } = useRecordCard(answer !== null && !("elsewhere" in answer));
  const elsewhere = answer && "elsewhere" in answer ? answer.elsewhere : null;
  const record = answer && !("elsewhere" in answer) ? answer : null;
  if (!record) {
    return (
      <main className="page">
        {elsewhere ? <p>{t("record.onDriver", { driver: elsewhere })}</p>
          : error instanceof ApiError && error.code === "not_allowed" ? <p>{t("notAllowed")}</p>
          : error && !(error instanceof ApiError && error.code === "unreachable") ? <p role="alert">{t("errorGeneric", { msg: (error as Error).message })}</p>
          : null}
      </main>
    );
  }
  // Drawn once it is known whether there is a card, so that the level does not stand there first and give way to it.
  if (cardLoading) return <main className="page" />;
  const v = recordView(record);
  const toNext = v.toNext === null ? null : t("record.toNext", { count: v.toNext, n: v.level + 1 });
  // The year only for what happened in another year, so the date column stays one line on a phone.
  const thisYear = new Date().getFullYear();
  const withYear = new Intl.DateTimeFormat(i18n.language, { year: "numeric", month: "short", day: "numeric" });
  const withoutYear = new Intl.DateTimeFormat(i18n.language, { month: "short", day: "numeric" });
  const day = (at: number) => { const d = new Date(at * 1000); return (d.getFullYear() === thisYear ? withoutYear : withYear).format(d); };
  return (
    <main className="page record">
      {card ? <PoolCard record={record} card={card} toNext={toNext} /> : (
        <section className="level">
          <h1 className="sr">{t("navRecord")}</h1>
          <Ring level={v.level} progress={v.progress} />
          <div className="stack tight">
            {toNext !== null ? <span>{toNext}</span> : null}
            <span className="muted small">{t("record.written", { n: record.tokens_written.toLocaleString(i18n.language) })}</span>
          </div>
        </section>
      )}

      <section className="stack">
        <h2>{t("record.devices")}</h2>
        <div className="shelf">
          {KINDS.map((k) => {
            const n = record.kinds[k] ?? 0;
            return (
              <div key={k} className={n ? "slot" : "slot empty"}>
                <div className="tile">
                  <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">{KIND_ICON[k]}</svg>
                </div>
                <span>{t(`record.kind.${k}`)}</span>
                {n ? <span className="muted small">{t(`record.count.${k}`, { n })}</span> : null}
              </div>
            );
          })}
        </div>
      </section>

      <section className="stack">
        <h2>{t("record.badges")}</h2>
        <div className="badges">
          {v.badges.map((b) => (
            <div key={b.id} className={b.at === null ? "badge locked" : "badge"}>
              <Medal id={b.id} earned={b.at !== null} />
              <div>
                <div className="name">{t(`record.badge.${b.id}.name`)}</div>
                {b.at === null ? <div className="what small">{t(`record.badge.${b.id}.how`)}</div> : null}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="stack">
        <h2>{t("record.timeline")}</h2>
        <ol className="timeline">
          {v.events.map((e, i) => {
            const { main, more } = eventText(t, e);
            return (
              <li key={i} className="event">
                <span className="muted small">{day(e.at)}</span>
                <span className={i === 0 ? "dot new" : "dot"} />
                <span>{main}{more.length ? <span className="muted"> · {more.join(" · ")}</span> : null}</span>
              </li>
            );
          })}
        </ol>
      </section>
      {card ? <Backup kept={card.months.length > 0 || record.level.reached > 1} saved={card.backup_saved ?? null} /> : null}
    </main>
  );
}
