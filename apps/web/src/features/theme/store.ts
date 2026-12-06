import { useSyncExternalStore } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";

export type ThemePreference = "system" | "light" | "dark";

interface ThemeState {
  preference: ThemePreference;
  setPreference: (preference: ThemePreference) => void;
}

export const useTheme = create<ThemeState>()(
  persist(
    (set) => ({
      preference: "system",
      setPreference: (preference) => set({ preference }),
    }),
    { name: "nebulith.theme" },
  ),
);

const DARK_QUERY = "(prefers-color-scheme: dark)";

export function resolvedTheme(preference: ThemePreference): "light" | "dark" {
  if (preference !== "system") return preference;
  return window.matchMedia?.(DARK_QUERY).matches ? "dark" : "light";
}

export function applyTheme(preference: ThemePreference): () => void {
  const apply = () =>
    document.documentElement.classList.toggle("dark", resolvedTheme(preference) === "dark");
  apply();
  const media = window.matchMedia?.(DARK_QUERY);
  media?.addEventListener("change", apply);
  return () => media?.removeEventListener("change", apply);
}

function subscribeToThemeClass(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return () => observer.disconnect();
}

export function useResolvedTheme(): "light" | "dark" {
  return useSyncExternalStore(subscribeToThemeClass, () =>
    document.documentElement.classList.contains("dark") ? "dark" : "light",
  );
}
