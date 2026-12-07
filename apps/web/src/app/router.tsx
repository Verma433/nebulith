import { createRootRoute, createRoute, createRouter, Link, redirect } from "@tanstack/react-router";
import { buttonClass } from "@/components/ui/button-styles";
import { EmptyState } from "@/components/ui/misc";
import { AuditPage } from "@/features/admin/audit-page";
import { GroupsPage } from "@/features/admin/groups-page";
import { QuotasPage } from "@/features/admin/quotas-page";
import { UsersPage } from "@/features/admin/users-page";
import { parseRunIds } from "@/features/compare/compare";
import { ComparePage } from "@/features/compare/compare-page";
import { ModelsPage } from "@/features/models/models-page";
import { NewRunPage } from "@/features/new-run/new-run-page";
import { PlaygroundPage } from "@/features/playground/playground-page";
import { PresetsPage } from "@/features/presets/presets-page";
import { ProjectPage } from "@/features/projects/project-page";
import { ProjectsPage } from "@/features/projects/projects-page";
import { RunPage } from "@/features/runs/run-page";
import { RunsPage } from "@/features/runs/runs-page";
import { AccountPage } from "@/features/session/account-page";
import { SettingsPage } from "@/features/settings/settings-page";
import { TargetsPage } from "@/features/targets/targets-page";
import { Shell } from "./shell";

const rootRoute = createRootRoute({
  component: Shell,
  notFoundComponent: () => (
    <EmptyState
      title="Page not found"
      description="This address does not match any page."
      action={
        <Link to="/runs" className={buttonClass()}>
          Go to runs
        </Link>
      }
    />
  ),
});

const indexRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/",
  beforeLoad: () => {
    throw redirect({ to: "/runs" });
  },
});

const runsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/runs",
  component: RunsPage,
});

const runRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/runs/$runId",
  component: function RunRoute() {
    const { runId } = runRoute.useParams();
    return <RunPage key={runId} runId={runId} />;
  },
});

const playgroundRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/runs/$runId/playground",
  validateSearch: (search: Record<string, unknown>): { checkpoint?: string } =>
    typeof search.checkpoint === "string" ? { checkpoint: search.checkpoint } : {},
  component: function PlaygroundRoute() {
    const { runId } = playgroundRoute.useParams();
    const { checkpoint } = playgroundRoute.useSearch();
    return <PlaygroundPage key={runId} runId={runId} checkpoint={checkpoint} />;
  },
});

const compareRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/compare",
  validateSearch: (search: Record<string, unknown>): { runs?: string } =>
    typeof search.runs === "string" ? { runs: search.runs } : {},
  component: function CompareRoute() {
    const { runs } = compareRoute.useSearch();
    return <ComparePage ids={parseRunIds(runs)} />;
  },
});

const newRunRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/new",
  component: NewRunPage,
});
const projectsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/projects",
  component: ProjectsPage,
});
const projectRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/projects/$name",
  component: function ProjectRoute() {
    const { name } = projectRoute.useParams();
    return <ProjectPage key={name} name={name} />;
  },
});
const modelsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/models",
  component: ModelsPage,
});
const presetsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/presets",
  component: PresetsPage,
});
const targetsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/targets",
  component: TargetsPage,
});
const settingsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/settings",
  component: SettingsPage,
});

const accountRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/account",
  component: AccountPage,
});
const usersRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/admin/users",
  component: UsersPage,
});
const groupsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/admin/groups",
  component: GroupsPage,
});
const quotasRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/admin/quotas",
  component: QuotasPage,
});
const auditRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/admin/audit",
  component: AuditPage,
});

const routeTree = rootRoute.addChildren([
  indexRoute,
  runsRoute,
  runRoute,
  playgroundRoute,
  compareRoute,
  newRunRoute,
  projectsRoute,
  projectRoute,
  modelsRoute,
  presetsRoute,
  targetsRoute,
  settingsRoute,
  accountRoute,
  usersRoute,
  groupsRoute,
  quotasRoute,
  auditRoute,
]);

export function createAppRouter() {
  return createRouter({ routeTree, defaultPreload: "intent", scrollRestoration: true });
}

declare module "@tanstack/react-router" {
  interface Register {
    router: ReturnType<typeof createAppRouter>;
  }
}
