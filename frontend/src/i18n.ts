// The page's words in four languages (docs/product.md, "用字與語言"). Keys hold dots, so they are not nested.
import i18n from "i18next";
import { initReactI18next } from "react-i18next";
import en from "./locales/en.json";
import ja from "./locales/ja.json";
import zhHans from "./locales/zh-Hans.json";
import zhHant from "./locales/zh-Hant.json";

export const LANGS: [string, string][] = [
  ["zh-Hant", "繁體中文"],
  ["zh-Hans", "简体中文"],
  ["en", "English"],
  ["ja", "日本語"],
];

export const RESOURCES = { "zh-Hant": zhHant, "zh-Hans": zhHans, en, ja } as const;

// A saved choice wins; otherwise the browser's language, mapped onto the four.
export function pickLanguage(saved: string | null, browser: string | undefined): string {
  if (saved && saved in RESOURCES) return saved;
  const b = (browser || "").toLowerCase();
  if (b.startsWith("zh")) return /hans|cn|sg/.test(b) ? "zh-Hans" : "zh-Hant";
  if (b.startsWith("ja")) return "ja";
  return "en";
}

// Where someone on another version reads how to update: that part of the public README, in Chinese or in English.
export function updateGuide(lang: string): string {
  const [page, part] = lang.startsWith("zh") ? ["README.zh-TW.md", "更新"] : ["README.md", "updating"];
  return `https://github.com/fjotur/fjotur/blob/main/${page}#${encodeURIComponent(part)}`;
}

// A line's words without the tags that say which of them are a link: for where only text can go.
export function plain(words: string): string {
  return words.replace(/<\/?update>/g, "");
}

export function startI18n(lang: string) {
  return i18n.use(initReactI18next).init({
    resources: Object.fromEntries(Object.entries(RESOURCES).map(([l, words]) => [l, { translation: words }])),
    lng: lang,
    fallbackLng: "en",
    keySeparator: false,
    nsSeparator: false,
    interpolation: { escapeValue: false }, // React escapes text itself
  });
}

export default i18n;
