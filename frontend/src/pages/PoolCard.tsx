// The pool's card: its name, its level, what it has done, and its year rings; saved as a picture, or given a name.
import { useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { nameSize, save, type CardLook, type CardWords } from "../cardPicture";
import { useAct, useApi, useNotice } from "../data";
import type { PoolCard as Card, PoolRecord, RingKind } from "../host";
import { arcs, FIRST, members, monthsKept, path, ringKinds, roughly } from "../rings";
import { shortName } from "../view";

// How long, in years from the twelfth month on: "1 year 3 months", "4 years".
export function howLong(t: TFunction, count: number): string {
  const [years, months] = [Math.floor(count / 12), count % 12];
  const said = (unit: string, n: number) => t(`card.${unit}${n === 1 ? "One" : "Many"}`, { n });
  return !years ? said("months", months) : !months ? said("years", years) : t("card.yearsAnd", { years: said("years", years), months: said("months", months) });
}

export function cardWords(t: TFunction, lang: string, level: number, card: Card): CardWords {
  const n = members(card).length;
  const written = roughly(card.tokens, lang);
  const count = (key: string, of: number, vars = {}) => t(`card.${key}${of === 1 ? "One" : "Many"}`, { n: of, ...vars });
  const rows: [string, string | null][] = [
    ["members", n === 0 ? null : card.memory_tier_gb === null ? count("computers", n) : count("computersGb", n, { gb: card.memory_tier_gb })],
    ["largest", card.largest_model ? shortName(card.largest_model) : null],
    ["written", card.tokens > 0 ? t(`card.tokens.${written.unit}`, { n: written.n }) : null],
    ["kept", card.months.length ? howLong(t, monthsKept(card)) : null],
  ];
  return {
    name: card.name ?? t("card.unnamed"),
    level: t("record.levelN", { n: level }),
    rows: rows.flatMap(([key, said]) => (said === null ? [] : [[t(`card.${key}`), said] as [string, string]])),
  };
}

const KINDS: RingKind[] = ["mac", "nvidia", "amd", "cpu"];

// The card's colours as the page draws it, so the picture is the card that was looked at.
function lookOf(card: HTMLElement): CardLook {
  const s = getComputedStyle(card);
  const said = (name: string) => s.getPropertyValue(name).trim();
  const each = <T,>(of: (k: RingKind) => T) => Object.fromEntries(KINDS.map((k) => [k, of(k)])) as Record<RingKind, T>;
  return { ground: s.backgroundColor, ink: s.color, muted: said("--muted"), accent: said("--accent"), font: s.fontFamily, kinds: each((k) => said(`--ring-${k}`)), now: each((k) => Number(said(`--now-${k}`))) };
}

export function PoolCard({ record, card, toNext }: { record: PoolRecord; card: Card; toNext: string | null }) {
  const { t, i18n } = useTranslation();
  const api = useApi();
  const act = useAct();
  const { setNotice } = useNotice();
  const drawn = useMemo(() => arcs(card), [card]);
  const rings = drawn.length ? drawn[drawn.length - 1].ring + 1 : 0;
  const box = useRef<HTMLDivElement>(null);
  const [naming, setNaming] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const words = cardWords(t, i18n.language, record.level.level, naming === null ? card : { ...card, name: naming.trim() || null });
  const saveName = async () => {
    if (naming === null || saving) return;
    if (naming.trim() === (card.name ?? "")) return setNaming(null);
    setSaving(true);
    const kept = await act(() => api.namePool(naming.trim()));
    setSaving(false);
    if (kept !== null) setNaming(null);
  };
  const savePicture = () => save(words, drawn, lookOf(box.current!)).catch((e: Error) => setNotice({ key: "errorGeneric", vars: { msg: e.message } }));
  return (
    <section className="stack">
      <div className="pool-card" ref={box}>
        <div className="who">
          <h1 style={{ "--name": nameSize(words.name) } as React.CSSProperties}>{words.name}</h1>
          <p className="lv">{words.level}</p>
          <dl>{words.rows.map(([label, said]) => <div key={label}><dt>{label}</dt><dd>{said}</dd></div>)}</dl>
        </div>
        {rings ? null : <svg className="rings" viewBox="-100 -100 200 200" aria-hidden="true"><circle className="to-come" r={FIRST} /></svg>}
        {rings ? <svg className="rings" viewBox="-100 -100 200 200" role="img" aria-label={t("card.rings", { n: rings })}>
          {drawn.map((a, i) => (
            <path key={i} d={path(a)} strokeWidth={a.thick.toFixed(3)} className={`${a.kind}${a.now ? " now" : ""}`} style={{ "--at": a.ring / rings } as React.CSSProperties} />
          ))}
        </svg> : null}
        <span className="mark" aria-hidden="true">Fjotur</span>
      </div>
      <div className="ring-key small">
        {ringKinds(card).map(({ kind, tier }) => <span key={kind} className={kind}>{tier === null ? t(`card.kind.${kind}`) : t("card.kindGb", { kind: t(`card.kind.${kind}`), gb: tier })}</span>)}
        {drawn.some((a) => a.now) ? <span className="now">{t("card.thisMonth")}</span> : null}
      </div>
      <div className="card-foot">
        {naming === null ? (
          <>
            {rings ? <button type="button" className="primary" onClick={savePicture}>{t("card.save")}</button> : null}
            <button type="button" className="second" onClick={() => setNaming(card.name ?? "")}>{t(card.name === null ? "card.giveName" : "card.rename")}</button>
          </>
        ) : (
          <form onSubmit={(e) => { e.preventDefault(); saveName(); }}>
            <input className="field" autoFocus maxLength={40} value={naming} aria-label={t("card.name")} readOnly={saving}
              onChange={(e) => setNaming(e.target.value)} onKeyDown={(e) => { if (e.key === "Escape") setNaming(null); }} />
            <button type="submit" className="primary" disabled={saving}>{t("renameSave")}</button>
            <button type="button" className="second" onClick={() => setNaming(null)}>{t("cancel")}</button>
          </form>
        )}
        {toNext !== null ? <span className="muted small to-next">{toNext}</span> : null}
      </div>
    </section>
  );
}
