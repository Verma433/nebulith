import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef } from "react";
import { useRuns } from "@/lib/api/hooks";
import type { RunStatus } from "@/lib/api/types";
import { finishedRuns, notificationText, statuses } from "./finished";
import { notificationsSupported, useNotificationSettings } from "./store";

export function RunNotifications() {
  const enabled = useNotificationSettings((state) => state.enabled);
  return enabled && notificationsSupported() ? <FinishedRunWatcher /> : null;
}

function FinishedRunWatcher() {
  const runs = useRuns();
  const navigate = useNavigate();
  const seen = useRef<Map<string, RunStatus> | null>(null);

  useEffect(() => {
    if (!runs.data) return;
    const previous = seen.current;
    seen.current = statuses(runs.data);
    if (!previous || Notification.permission !== "granted") return;
    for (const run of finishedRuns(previous, runs.data)) {
      const { title, body } = notificationText(run);
      const notification = new Notification(title, { body, tag: `run-${run.id}` });
      notification.onclick = () => {
        window.focus();
        void navigate({ to: "/runs/$runId", params: { runId: run.id } });
      };
    }
  }, [runs.data, navigate]);

  return null;
}
