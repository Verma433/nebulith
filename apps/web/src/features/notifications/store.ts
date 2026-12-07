import { create } from "zustand";
import { persist } from "zustand/middleware";

interface NotificationState {
  enabled: boolean;
  setEnabled: (enabled: boolean) => void;
}

export const useNotificationSettings = create<NotificationState>()(
  persist(
    (set) => ({
      enabled: false,
      setEnabled: (enabled) => set({ enabled }),
    }),
    { name: "nebulith.notifications" },
  ),
);

export function notificationsSupported(): boolean {
  return typeof window !== "undefined" && "Notification" in window;
}
