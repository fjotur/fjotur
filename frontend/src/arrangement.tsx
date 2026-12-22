// Where the Models screen's arrangement is kept. The page is given one store at its start: the browser's storage for a
// real pool, memory for the made-up one. It is kept per browser, as the theme and the chats are: the pool has no place
// for page settings, and how one person lays out a list is theirs, not the pool's.
import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import { readArrangement, type Arrangement } from "./view";

export interface ArrangementStore {
  load(): Arrangement | null;
  save(a: Arrangement | null): void; // null: back to the families
}

export function storageArrangement(storage: Storage, key = "fjotur.models.arrangement"): ArrangementStore {
  return {
    load: () => readArrangement(storage.getItem(key)),
    save(a) {
      try {
        if (a) storage.setItem(key, JSON.stringify(a));
        else storage.removeItem(key);
      } catch {
        // A full storage keeps the arrangement before; the screen still shows the new one until the page is opened again.
      }
    },
  };
}

export function memoryArrangement(start: Arrangement | null = null): ArrangementStore {
  let kept = start;
  return { load: () => kept, save: (a) => void (kept = a) };
}

const Store = createContext<ArrangementStore>(memoryArrangement());

export function ArrangementProvider({ store, children }: { store: ArrangementStore; children: ReactNode }) {
  return <Store.Provider value={store}>{children}</Store.Provider>;
}

export function useArrangement(): [Arrangement | null, (a: Arrangement | null) => void] {
  const store = useContext(Store);
  const [kept, setKept] = useState(() => store.load());
  const keep = useCallback((a: Arrangement | null) => {
    store.save(a);
    setKept(a);
  }, [store]);
  return [kept, keep];
}
