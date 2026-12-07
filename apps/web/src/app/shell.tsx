import { Link, Outlet } from "@tanstack/react-router";
import {
  Bookmark,
  Boxes,
  FlaskConical,
  FolderKanban,
  Gauge,
  LogOut,
  Moon,
  Plus,
  ScrollText,
  Server,
  Settings,
  Sun,
  UserRound,
  Users,
  UsersRound,
} from "lucide-react";
import type { ReactNode } from "react";
import { Logo } from "@/components/logo";
import { RunNotifications } from "@/features/notifications/run-notifications";
import { useAccess } from "@/features/session/use-access";
import { useSignOut } from "@/features/session/use-sign-out";
import { resolvedTheme, useTheme } from "@/features/theme/store";
import { useSession } from "@/lib/api/account-hooks";
import { useHealth, useTargets } from "@/lib/api/hooks";
import { cn } from "@/lib/cn";

type NavTarget =
  | "/runs"
  | "/new"
  | "/projects"
  | "/models"
  | "/presets"
  | "/targets"
  | "/settings"
  | "/account"
  | "/admin/users"
  | "/admin/groups"
  | "/admin/quotas"
  | "/admin/audit";

interface NavItem {
  to: NavTarget;
  label: string;
  icon: ReactNode;
}

const NAV: NavItem[] = [
  { to: "/runs", label: "Runs", icon: <FlaskConical /> },
  { to: "/new", label: "New run", icon: <Plus /> },
  { to: "/projects", label: "Projects", icon: <FolderKanban /> },
  { to: "/models", label: "Models", icon: <Boxes /> },
  { to: "/presets", label: "Presets", icon: <Bookmark /> },
  { to: "/targets", label: "Targets", icon: <Server /> },
  { to: "/settings", label: "Settings", icon: <Settings /> },
];

const ACCOUNT: NavItem = { to: "/account", label: "Account", icon: <UserRound /> };

const ADMIN: NavItem[] = [
  { to: "/admin/users", label: "Users", icon: <Users /> },
  { to: "/admin/groups", label: "Groups", icon: <UsersRound /> },
  { to: "/admin/quotas", label: "Quotas", icon: <Gauge /> },
  { to: "/admin/audit", label: "Audit log", icon: <ScrollText /> },
];

const NAV_LINK =
  "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-sm font-medium text-muted transition-colors hover:bg-raised hover:text-fg [&_svg]:size-4";

export function Shell() {
  const access = useAccess();
  const session = useSession();
  const viewer = session.data?.user?.role === "viewer";
  const items = [
    ...NAV.filter((item) => !(viewer && item.to === "/new")),
    ...(access.multiUser ? [ACCOUNT] : []),
  ];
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
        <nav aria-label="Main" className="flex-1 space-y-0.5 overflow-y-auto px-2">
          {items.map((item) => (
            <NavLink key={item.to} item={item} />
          ))}
          {access.multiUser && access.admin && (
            <>
              <p className="px-2.5 pt-4 pb-1 text-[11px] font-semibold tracking-wide text-faint uppercase">
                Administration
              </p>
              {ADMIN.map((item) => (
                <NavLink key={item.to} item={item} />
              ))}
            </>
          )}
        </nav>
        {access.multiUser && <UserFooter />}
        <StatusFooter />
      </aside>
      <RunNotifications />
      <main id="main" className="min-w-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[1400px] px-6 py-6 lg:px-8">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

function NavLink({ item }: { item: NavItem }) {
  return (
    <Link
      to={item.to}
      className={NAV_LINK}
      activeProps={{ className: "bg-accent-soft !text-accent hover:bg-accent-soft" }}
      activeOptions={{ exact: item.to !== "/runs" && item.to !== "/projects" }}
    >
      {item.icon}
      {item.label}
    </Link>
  );
}

function UserFooter() {
  const session = useSession();
  const { signOut, pending } = useSignOut();
  const user = session.data?.user;
  if (!user) return null;
  return (
    <div className="flex items-center justify-between gap-2 border-t border-line px-4 py-3">
      <div className="min-w-0 text-xs">
        <p className="truncate font-medium">{user.display_name || user.username}</p>
        <p className="truncate text-faint">
          {user.username} · {user.role}
        </p>
      </div>
      <button
        type="button"
        aria-label="Sign out"
        title="Sign out"
        disabled={pending}
        onClick={signOut}
        className="rounded-md p-1.5 text-muted hover:bg-raised hover:text-fg disabled:opacity-50"
      >
        <LogOut className="size-4" />
      </button>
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
