import { BellRing, LogOut, Monitor, Moon, Sun } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { PageHeader } from "@/components/ui/misc";
import { Segmented } from "@/components/ui/segmented";
import { Switch } from "@/components/ui/switch";
import { useConnection } from "@/features/connection/store";
import { notificationsSupported, useNotificationSettings } from "@/features/notifications/store";
import { UsageCard } from "@/features/quotas/usage-card";
import { useAccess } from "@/features/session/use-access";
import { useSignOut } from "@/features/session/use-sign-out";
import { type ThemePreference, useTheme } from "@/features/theme/store";
import { useHealth } from "@/lib/api/hooks";
import { cn } from "@/lib/cn";

const THEMES: { value: ThemePreference; label: string; icon: typeof Sun }[] = [
  { value: "system", label: "System", icon: Monitor },
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
];

export function SettingsPage() {
  const { preference, setPreference } = useTheme();
  const { connection, source, disconnect } = useConnection();
  const { signOut } = useSignOut();
  const health = useHealth();
  const access = useAccess();

  return (
    <div className="max-w-3xl">
      <PageHeader title="Settings" />
      <div className="space-y-4">
        <Card>
          <CardHeader
            title="Appearance"
            description="Follow the operating system or pick a theme."
          />
          <CardBody>
            <Segmented
              legend="Theme"
              variant="tiles"
              className="sm:max-w-md"
              value={preference}
              onChange={setPreference}
              options={THEMES.map(({ value, label, icon: Icon }) => ({
                value,
                label: (
                  <>
                    <Icon aria-hidden />
                    {label}
                  </>
                ),
              }))}
            />
          </CardBody>
        </Card>

        <NotificationsCard />
        {!access.multiUser && <UsageCard />}

        <Card>
          <CardHeader
            title="Connection"
            description={
              source === "desktop"
                ? "Managed by the desktop app."
                : "The control plane this window talks to."
            }
            actions={
              source !== "desktop" && (
                <Button
                  size="sm"
                  variant="danger"
                  onClick={source === "session" ? signOut : disconnect}
                >
                  <LogOut />
                  {source === "session" ? "Sign out" : "Disconnect"}
                </Button>
              )
            }
          />
          <CardBody>
            <dl className="space-y-2 text-sm">
              <Item label="Server" value={connection?.baseUrl || window.location.origin} mono />
              <Item label="Version" value={health.data?.version ?? "—"} mono />
              <Item
                label={source === "session" ? "Signed in with" : "Access token"}
                value={
                  source === "session"
                    ? "an account and a session cookie"
                    : source === "development"
                      ? "from VITE_NEBULITH_TOKEN"
                      : "stored for this session"
                }
              />
            </dl>
          </CardBody>
        </Card>

        <Card>
          <CardHeader title="About" />
          <CardBody className="space-y-2 text-sm text-muted">
            <p>
              Nebulith trains and fine-tunes language models on your own data and infrastructure. It
              sends no telemetry and checks for no updates; data and weights stay on your compute
              targets.
            </p>
            <p>
              Licensed under the Apache License 2.0. Built on PyTorch, Hugging Face Transformers,
              TRL, PEFT and Accelerate, FastAPI, React, TanStack and uPlot, each under its own
              open-source license.
            </p>
          </CardBody>
        </Card>
      </div>
    </div>
  );
}

function NotificationsCard() {
  const { enabled, setEnabled } = useNotificationSettings();
  const supported = notificationsSupported();
  const [denied, setDenied] = useState(supported && Notification.permission === "denied");

  const toggle = async (next: boolean) => {
    if (!next) {
      setEnabled(false);
      return;
    }
    const permission = await Notification.requestPermission();
    setDenied(permission === "denied");
    setEnabled(permission === "granted");
  };

  return (
    <Card>
      <CardHeader
        title="Notifications"
        description="Get a desktop notification when a run finishes, fails or is cancelled while this window is open."
      />
      <CardBody className="space-y-2 text-sm">
        <div className="flex items-center justify-between gap-4">
          <span className="flex items-center gap-2">
            <BellRing className="size-4 text-muted" aria-hidden />
            Desktop notifications
          </span>
          <Switch
            label="Desktop notifications"
            checked={enabled && !denied}
            disabled={!supported}
            onChange={(next) => void toggle(next)}
          />
        </div>
        {!supported && <p className="text-muted">This browser does not support notifications.</p>}
        {denied && (
          <p className="text-bad">Notifications are blocked; allow them in the browser settings.</p>
        )}
        <p className="text-muted">
          For e-mail, add addresses under notifications.email in a run's spec. The server sends them
          when it is configured with NEBULITH_SMTP_HOST.
        </p>
      </CardBody>
    </Card>
  );
}

function Item({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex items-center justify-between gap-4">
      <dt className="text-muted">{label}</dt>
      <dd className={cn("truncate", mono && "font-mono text-xs")}>{value}</dd>
    </div>
  );
}
