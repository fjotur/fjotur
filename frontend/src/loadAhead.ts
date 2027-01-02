import type { WarmthView } from "./view";

const AGAIN_MS = 60_000;

// As someone starts to type, the model they are about to ask is loaded meanwhile, where it was let go. Only its name is
// told to anyone: what is typed is not even given here, and leaves the page when it is sent. That it could not be loaded
// is not said: whoever asks is told then.
export function loadsAhead(load: (model: string) => Promise<unknown>, now: () => number = Date.now) {
  const last = new Map<string, number>();
  return (model: string, warmth: WarmthView | null): void => {
    if (!model || warmth?.state !== "cold" || now() - (last.get(model) ?? -Infinity) < AGAIN_MS) return;
    last.set(model, now());
    load(model).catch(() => {});
  };
}
