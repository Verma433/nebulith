import { create } from "zustand";
import type { Connection } from "@/lib/api/client";
import { desktopConnection } from "./desktop";

const STORAGE_KEY = "nebulith.connection";

export type ConnectionSource = "desktop" | "saved" | "development";

interface ConnectionState {
  status: "resolving" | "ready" | "missing";
  connection: Connection | null;
  source: ConnectionSource | null;
  resolve: () => Promise<void>;
  connect: (connection: Connection, remember: boolean) => void;
  disconnect: () => void;
}

export const useConnection = create<ConnectionState>((set, get) => ({
  status: "resolving",
  connection: null,
  source: null,

  async resolve() {
    const desktop = await desktopConnection().catch(() => null);
    if (desktop) {
      set({ status: "ready", connection: desktop, source: "desktop" });
      return;
    }
    const saved = readSaved();
    if (saved) {
      set({ status: "ready", connection: saved, source: "saved" });
      return;
    }
    const token = import.meta.env.VITE_NEBULITH_TOKEN;
    if (token) {
      set({ status: "ready", connection: { baseUrl: "", token }, source: "development" });
      return;
    }
    set({ status: "missing", connection: null, source: null });
  },

  connect(connection, remember) {
    clearSaved();
    (remember ? localStorage : sessionStorage).setItem(STORAGE_KEY, JSON.stringify(connection));
    set({ status: "ready", connection, source: "saved" });
  },

  disconnect() {
    if (get().source === "desktop") return;
    clearSaved();
    set({ status: "missing", connection: null, source: null });
  },
}));

function readSaved(): Connection | null {
  const raw = sessionStorage.getItem(STORAGE_KEY) ?? localStorage.getItem(STORAGE_KEY);
  if (!raw) return null;
  try {
    const value: unknown = JSON.parse(raw);
    if (isConnection(value)) return value;
  } catch {
    /* fall through to clearing a corrupt entry */
  }
  clearSaved();
  return null;
}

function clearSaved(): void {
  sessionStorage.removeItem(STORAGE_KEY);
  localStorage.removeItem(STORAGE_KEY);
}

function isConnection(value: unknown): value is Connection {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as Connection).baseUrl === "string" &&
    typeof (value as Connection).token === "string"
  );
}
