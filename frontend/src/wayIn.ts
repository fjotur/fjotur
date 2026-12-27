// The token this machine's host asks of whoever reads or changes anything. The page the host serves holds none, since
// every account of the machine can ask for it: `fjotur open` and the icon open the page with the token after the
// address's `#`, which a browser sends to nobody, and it is kept here, in the owner's own browser.
const KEPT = "fjotur.token";

type Store = Pick<Storage, "getItem" | "setItem">;

export const keptToken = (store: Store): string => store.getItem(KEPT) || "";

// The token in an address's hash, if one is there.
export function tokenIn(hash: string): string | null {
  return hash.match(/^#token=([A-Za-z0-9_-]+)$/)?.[1] ?? null;
}

// Takes the token out of the address as soon as the page opens, before anything else sees it, and keeps it.
export function takeToken(place: Pick<Location, "hash" | "pathname" | "search">, past: Pick<History, "replaceState">, store: Store): string {
  const brought = tokenIn(place.hash);
  if (brought) {
    store.setItem(KEPT, brought);
    past.replaceState(null, "", `${place.pathname}${place.search}`);
  }
  return brought ?? keptToken(store);
}
