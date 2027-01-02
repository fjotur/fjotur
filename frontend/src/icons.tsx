// The page's icons: one line weight and one size everywhere (18px drawn in a 24px box, a 1.5 stroke), so they read as
// one set. Each names what it stands for here, not what it draws.
import type { ComponentType } from "react";
import {
  Activity, ArrowUp, Award, Boxes, Brain, Cable, CalendarClock, Check, CircleCheck, CircleDashed, CircleSlash, Clock, Copy, Cpu, Dices, Download, FolderPlus, Gauge, Gpu, GripVertical, Hand, HardDrive, KeyRound, Layers,
  Laptop, LayoutGrid, Sun, SunMoon, ListChecks, MessageCircle, Monitor, Moon, Network, Pause, Pencil, Play, Plus, RotateCcw, Square, SquareTerminal, Trash2, TriangleAlert, Wifi, WifiOff, X,
  type LucideProps,
} from "lucide-react";

type Drawn = ComponentType<LucideProps>;

export function Icon({ of: Of, className, label }: { of: Drawn; className?: string; label?: string }) {
  return <Of size={18} strokeWidth={1.5} className={className ? `icon ${className}` : "icon"} aria-hidden={label ? undefined : true} aria-label={label} />;
}

// The screens, by the address each has in the page.
export const SCREEN_ICONS: Record<string, Drawn> = {
  overview: LayoutGrid,
  work: ListChecks,
  models: Boxes,
  chat: MessageCircle,
  record: Award,
  api: KeyRound,
  device: Monitor,
};

// What a unit is: a Mac, an NVIDIA card, a processor; a unit lent to command jobs is a processor too.
export function kindIcon(kind: string | null): Drawn {
  return kind === "mac" ? Laptop : kind === "nvidia" ? Gpu : Cpu;
}

// What a unit is doing, as the state names on the page have it.
export const STATE_ICONS: Record<string, Drawn> = {
  computing: Activity,
  jobs: Activity,
  loaded: CircleDashed,
  idle: Moon,
  yielded: Hand,
  waiting: Clock,
  paused: Pause,
  offline: WifiOff,
  downloading: Download,
  stalled: TriangleAlert,
};

// Where a batch stands, by the state names the host gives.
export const BATCH_ICONS: Record<string, Drawn> = {
  scheduled: CalendarClock,
  running: Activity,
  waiting_for: Clock,
  done: CircleCheck,
  done_with_failures: TriangleAlert,
  cancelled: CircleSlash,
  expired: CircleSlash,
};

// Where a model stands on this pool.
export const MODEL_ICONS = { running: Activity, downloading: Download, ready: HardDrive, missing: Download, failed: TriangleAlert };

export const THEME_ICONS: Record<string, Drawn> = { system: SunMoon, light: Sun, dark: Moon };

export const LINK_ICONS: Record<string, Drawn> = { wifi: Wifi, wired: Cable, ethernet: Cable };

export { ArrowUp, Brain, Check, Clock, Copy, Download, FolderPlus, GripVertical, Network, Pause, Pencil, Play, SquareTerminal, Dices, Gauge, Layers, Plus, RotateCcw, Square, Trash2, X };
