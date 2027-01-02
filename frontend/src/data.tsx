// The page's data: which Api is used (given from outside), and the host's reports kept fresh with TanStack Query.
import { createContext, useContext, useState, type ReactNode } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import type { Api } from "./api";
import { ApiError, isNoPool } from "./api";
import * as view from "./view";

const POLL_MS = 2000;
const ApiContext = createContext<Api | null>(null);

// One line the page shows after a change: a key of the page's words, with what fills it.
export interface Notice {
  key: string;
  vars?: Record<string, unknown>;
  since?: number; // for a restart, or a host not reached: when it was asked, in the host's seconds
}
const NoticeContext = createContext<{ notice: Notice | null; setNotice: (n: Notice | null) => void }>({ notice: null, setNotice: () => {} });
// Names the host has just confirmed, kept beside the reports until the pool's copy says them too (view.withGivenNames).
const NamesContext = createContext<{ given: Record<string, view.GivenName>; give: (machine: string, name: string | null) => void }>({ given: {}, give: () => {} });

export function ApiProvider({ api, children }: { api: Api; children: ReactNode }) {
  const [notice, setNotice] = useState<Notice | null>(null);
  const [given, setGiven] = useState<Record<string, view.GivenName>>({});
  const give = (machine: string, name: string | null) => setGiven((was) => ({ ...was, [machine]: { name, at: Date.now() / 1000 } }));
  return (
    <ApiContext.Provider value={api}>
      <NoticeContext.Provider value={{ notice, setNotice }}>
        <NamesContext.Provider value={{ given, give }}>{children}</NamesContext.Provider>
      </NoticeContext.Provider>
    </ApiContext.Provider>
  );
}

export function useNotice() {
  return useContext(NoticeContext);
}

// Say that the host has confirmed a machine's name, so every screen shows it before the pool's copy catches up.
export function useGiveName() {
  return useContext(NamesContext).give;
}

export function useApi(): Api {
  const api = useContext(ApiContext);
  if (!api) throw new Error("no Api given");
  return api;
}

// Everything the screens draw, worked out from the latest reports.
export function usePoolView() {
  const api = useApi();
  const status = useQuery({ queryKey: ["status"], queryFn: () => api.status(), refetchInterval: POLL_MS });
  const pool = useQuery({ queryKey: ["pool"], queryFn: () => api.pool(), refetchInterval: POLL_MS });
  const catalog = useQuery({ queryKey: ["catalog"], queryFn: () => api.catalog(), staleTime: Infinity, refetchInterval: (q) => (q.state.error ? POLL_MS : false) }); // read once, and again only until it answers
  const { given } = useContext(NamesContext);
  const now = Date.now() / 1000;
  const statusNow = view.statusInPageTime(status.data ?? null, status.dataUpdatedAt / 1000);
  const realPool = view.poolInPageTime(pool.data && !isNoPool(pool.data) ? pool.data : null, pool.dataUpdatedAt / 1000);
  const list = view.withGivenNames(view.machines(statusNow, realPool, now), given, now);
  const modelList = view.models(catalog.data ?? null, list, realPool, status.data?.serve_change ?? null, status.data?.would_lack_gib,
    status.dataUpdatedAt / 1000 || undefined, status.data?.downloads);
  return {
    status: statusNow,
    error: status.error || pool.error || catalog.error,
    // Until all three have answered once, what the screens draw from them is not known yet.
    loading: status.isLoading || pool.isLoading || catalog.isLoading,
    machines: list,
    // A machine as the person named it: everything else keeps using its own name.
    labelOf: (name: string) => list.find((m) => m.name === name)?.label ?? name,
    models: modelList,
    catalog: catalog.data ?? null,
    lent: view.lentByPool(realPool, list),
    summary: view.summary(list, modelList),
    // Where the pool lives, and why this page may not have it: what the overview says above the list.
    driver: (realPool?.driver ?? realPool?.via ?? (isNoPool(pool.data) ? pool.data.driver : null)) || null,
    isDriver: status.data?.driver !== false,
    noPool: isNoPool(pool.data) ? pool.data.noPool : null,
    poolStale: realPool?.stale ? { via: realPool.via ?? "", age: realPool.age_s ?? 0 } : null,
    otherVersions: view.otherVersions(realPool),
    driverVersion: realPool?.version ?? null,
    askers: view.askers(list, realPool),
    lentMost: realPool?.lent_most ?? null,
  };
}

// Run a change, then read the reports again so the screen shows its effect. A change the host answers with
// `restarting` says so until the host is back; one that fails says why. `says`: the
// line for a refusal only this change can meet.
// Less kept for the owner of this computer, as they choose it where memory is short.
export function useKeepLess() {
  const api = useApi(), act = useAct();
  return (gib: number) => void act(() => api.setYield({ keep_free_gib: gib }));
}

export function useAct() {
  const client = useQueryClient();
  const { setNotice } = useNotice();
  return async <T,>(fn: () => Promise<T>, says?: (e: ApiError) => Notice | null): Promise<T | null> => {
    try {
      const result = await fn();
      setNotice((result as { restarting?: boolean } | null)?.restarting ? { key: "restarting", since: Date.now() / 1000 } : null);
      return result;
    } catch (e) {
      const said = e instanceof ApiError ? says?.(e) : null;
      if (said) setNotice(said);
      else if (e instanceof ApiError && e.code === "not_driver") setNotice({ key: "onDriver", vars: { driver: String(e.data.driver || "") || "?" } });
      else if (e instanceof ApiError && (e.code === "not_allowed" || e.code === "refused")) setNotice({ key: "notAllowed" });
      else if (e instanceof ApiError && e.code === "unreachable") setNotice({ key: "unreachable", since: Date.now() / 1000 });
      else setNotice({ key: "errorGeneric", vars: { msg: (e as Error).message } });
      return null;
    } finally {
      await client.invalidateQueries();
    }
  };
}

// Usage statistics: whether this host collects them, what the person chose, and what it would send.
export function useUsage() {
  const api = useApi();
  const usage = useQuery({ queryKey: ["usage"], queryFn: () => api.usage(), staleTime: 60_000 });
  return { usage: usage.data ?? null, loading: usage.isLoading };
}

// The pool's record: null when the host keeps none, so the page shows no record screen.
export function useRecord() {
  const api = useApi();
  const record = useQuery({ queryKey: ["record"], queryFn: () => api.record(), staleTime: 30_000 });
  return { record: record.data ?? null, error: record.error, loading: record.isLoading };
}

// The pool's card, where the host keeps one: asked for only where the record is kept.
export function useRecordCard(enabled: boolean) {
  const api = useApi();
  const card = useQuery({ queryKey: ["record", "card"], queryFn: () => api.recordCard(), staleTime: 30_000, enabled });
  return { card: card.data ?? null, loading: card.isLoading };
}

// The pool's entry and its key. Read with the rest of the page's first reports, so the API screen is drawn whole on a
// reload and is already known when someone goes to it. On another machine than the driver (``member``) it comes and goes
// with what the driver says, so it is asked again and again while it is shown.
export function useEndpoint(enabled = true, member = false) {
  const api = useApi();
  const q = useQuery({ queryKey: ["endpoint"], queryFn: () => api.endpoint(), retry: false, enabled, refetchInterval: member ? POLL_MS : false });
  return { endpoint: q.data ?? null, error: q.error, loading: q.isLoading };
}

// Batches: the list for the overview, one batch and its pieces for its own screen. A host without batches gives null.
export function useBatches() {
  const api = useApi();
  const q = useQuery({ queryKey: ["batches"], queryFn: () => api.batches(), refetchInterval: POLL_MS });
  return { batches: q.data ?? null, error: q.error, loading: q.isLoading };
}

export function useBatch(id: string) {
  const api = useApi();
  const batch = useQuery({ queryKey: ["batch", id], queryFn: () => api.batch(id), refetchInterval: POLL_MS, enabled: Boolean(id) });
  const active = batch.data ? ["scheduled", "running", "waiting_for"].includes(batch.data.state) : true;
  // The pieces are read again whenever the counts move, so the last ones done before the batch ends are not missed.
  const c = batch.data?.counts;
  const step = c ? `${batch.data!.state}/${c.done}/${c.failed}/${c.unreadable}/${c.too_long}` : "";
  const pieces = useQuery({ queryKey: ["batch", id, "pieces", step], queryFn: () => api.batchResults(id), refetchInterval: active ? POLL_MS * 2 : false, enabled: Boolean(id), placeholderData: (previous) => previous });
  return { batch: batch.data ?? null, pieces: pieces.data ?? null, error: batch.error };
}

export function usePlan(id: string | null | undefined) {
  const api = useApi();
  const q = useQuery({ queryKey: ["plan", id], queryFn: () => api.plan(id!), enabled: Boolean(id), staleTime: 60_000 });
  return q.data ?? null;
}

// A machine with no pool yet: what the setup screen draws. Read often while a pool is being made, now and then while
// none is, and once otherwise. Its last answer is kept while the host restarts as the pool's driver.
export function useSetup() {
  const api = useApi();
  const q = useQuery({
    queryKey: ["setup"],
    queryFn: () => api.setup(),
    refetchInterval: (query) => {
      const stage = query.state.data?.stage;
      return stage === "creating" ? POLL_MS / 2 : stage === "no_pool" ? POLL_MS : false;
    },
  });
  return { setup: q.data ?? null, loading: q.isLoading, error: q.error, answeredAt: q.dataUpdatedAt / 1000 };
}
