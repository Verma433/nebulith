import { LogOut, Monitor, Moon, Sun } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { PageHeader } from "@/components/ui/misc";
import { Segmented } from "@/components/ui/segmented";
import { useConnection } from "@/features/connection/store";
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
  const health = useHealth();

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
                <Button size="sm" variant="danger" onClick={disconnect}>
                  <LogOut />
                  Disconnect
                </Button>
              )
            }
          />
          <CardBody>
            <dl className="space-y-2 text-sm">
              <Item label="Server" value={connection?.baseUrl || window.location.origin} mono />
              <Item label="Version" value={health.data?.version ?? "—"} mono />
              <Item
                label="Access token"
                value={
                  source === "development" ? "from VITE_NEBULITH_TOKEN" : "stored for this session"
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

function Item({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex items-center justify-between gap-4">
      <dt className="text-muted">{label}</dt>
      <dd className={cn("truncate", mono && "font-mono text-xs")}>{value}</dd>
    </div>
  );
}
