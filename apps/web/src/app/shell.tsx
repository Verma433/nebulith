import { Link, Outlet } from "@tanstack/react-router";
import { FlaskConical, Moon, Plus, Server, Settings, Sun } from "lucide-react";
import type { ReactNode } from "react";
import { Logo } from "@/components/logo";
import { resolvedTheme, useTheme } from "@/features/theme/store";
import { useHealth, useTargets } from "@/lib/api/hooks";
import { cn } from "@/lib/cn";

const NAV: { to: "/runs" | "/new" | "/targets" | "/settings"; label: string; icon: ReactNode }[] = [
  { to: "/runs", label: "Runs", icon: <FlaskConical /> },
  { to: "/new", label: "New run", icon: <Plus /> },
  { to: "/targets", label: "Targets", icon: <Server /> },
  { to: "/settings", label: "Settings", icon: <Settings /> },
];

export function Shell() {
  return (
    <div className="flex h-full">
      <a
        href="#main"
        className="sr-only z-50 rounded-md bg-accent px-3 py-2 text-on-accent focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to content
      </a>
      <aside className="flex w-56 shrink-0 flex-col border-r border-line bg-surface">
        <div className="px-4 pt-5 pb-6">
          <Logo />
        </div>
        <nav aria-label="Main" className="flex-1 space-y-0.5 px-2">
          {NAV.map((item) => (
            <Link
              key={item.to}
              to={item.to}
              className="flex items-center gap-2.5 rounded-md px-2.5 py-2 text-sm font-medium text-muted transition-colors hover:bg-raised hover:text-fg [&_svg]:size-4"
              activeProps={{ className: "bg-accent-soft !text-accent hover:bg-accent-soft" }}
              activeOptions={{ exact: item.to !== "/runs" }}
            >
              {item.icon}
              {item.label}
            </Link>
          ))}
        </nav>
        <StatusFooter />
      </aside>
      <main id="main" className="min-w-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[1400px] px-6 py-6 lg:px-8">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

function StatusFooter() {
  const health = useHealth();
  const targets = useTargets();
  const { preference, setPreference } = useTheme();
  const dark = resolvedTheme(preference) === "dark";
  const connected = targets.data?.filter((target) => target.connected).length ?? 0;
  const online = health.isSuccess;

  return (
    <div className="flex items-center justify-between gap-2 border-t border-line px-4 py-3">
      <div className="min-w-0 text-xs">
        <p className="flex items-center gap-1.5 font-medium">
          <span className={cn("size-1.5 rounded-full", online ? "bg-ok" : "bg-bad")} aria-hidden />
          {online ? "Connected" : health.isPending ? "Connecting…" : "Server unreachable"}
        </p>
        <p className="tabular truncate text-faint">
          {online
            ? `v${health.data.version} · ${connected} target${connected === 1 ? "" : "s"} online`
            : " "}
        </p>
      </div>
      <button
        type="button"
        aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
        onClick={() => setPreference(dark ? "light" : "dark")}
        className="rounded-md p-1.5 text-muted hover:bg-raised hover:text-fg"
      >
        {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
      </button>
    </div>
  );
}
