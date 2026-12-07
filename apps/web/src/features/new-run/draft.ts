import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { RunParent, Spec } from "@/lib/api/types";
import { type Path, setAt, unsetAt } from "@/lib/spec/paths";
import { STARTER } from "./templates";

export const ADVANCED_SECTIONS = [
  "tokenizer",
  "evaluation",
  "checkpointing",
  "early_stopping",
  "output",
  "tracking",
  "notifications",
];

interface DraftState {
  spec: Spec;
  target: string;
  origin: RunParent | null;
  collapsed: string[];
  set: (path: Path, value: unknown) => void;
  unset: (path: Path, floor?: number) => void;
  replace: (spec: Spec, origin?: RunParent | null, target?: string) => void;
  unlink: () => void;
  setTarget: (target: string) => void;
  toggle: (section: string) => void;
  reveal: (section: string) => void;
}

export const useDraft = create<DraftState>()(
  persist(
    (set) => ({
      spec: structuredClone(STARTER.spec),
      target: "local",
      origin: null,
      collapsed: ADVANCED_SECTIONS,
      set: (path, value) => set((state) => ({ spec: setAt(state.spec, path, value) })),
      unset: (path, floor = 0) => set((state) => ({ spec: unsetAt(state.spec, path, floor) })),
      replace: (spec, origin = null, target) =>
        set((state) => ({
          spec: structuredClone(spec),
          origin,
          target: target ?? state.target,
        })),
      unlink: () => set({ origin: null }),
      setTarget: (target) => set({ target }),
      toggle: (section) =>
        set((state) => ({
          collapsed: state.collapsed.includes(section)
            ? state.collapsed.filter((name) => name !== section)
            : [...state.collapsed, section],
        })),
      reveal: (section) =>
        set((state) => ({ collapsed: state.collapsed.filter((name) => name !== section) })),
    }),
    {
      name: "nebulith.draft",
      storage: createJSONStorage(() => sessionStorage),
      version: 1,
    },
  ),
);
