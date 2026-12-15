// Light or dark: the system's choice unless the person picked one here, kept like the language.
export type Theme = "system" | "light" | "dark";

const KEY = "fjotur.theme";

export function savedTheme(store: Pick<Storage, "getItem">): Theme {
  const kept = store.getItem(KEY);
  return kept === "light" || kept === "dark" ? kept : "system";
}

export function keepTheme(store: Pick<Storage, "setItem" | "removeItem">, theme: Theme): void {
  if (theme === "system") store.removeItem(KEY);
  else store.setItem(KEY, theme);
}

// On the page's root: no mark follows the system, through the stylesheet's own media query.
export function applyTheme(root: HTMLElement, theme: Theme): void {
  if (theme === "system") delete root.dataset.theme;
  else root.dataset.theme = theme;
}

// One button goes round the three.
export function nextTheme(theme: Theme): Theme {
  return theme === "system" ? "light" : theme === "light" ? "dark" : "system";
}
