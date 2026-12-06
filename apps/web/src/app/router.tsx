import { createRootRoute, createRoute, createRouter, Link, redirect } from "@tanstack/react-router";
import { buttonClass } from "@/components/ui/button-styles";
import { EmptyState } from "@/components/ui/misc";
import { NewRunPage } from "@/features/new-run/new-run-page";
import { RunPage } from "@/features/runs/run-page";
import { RunsPage } from "@/features/runs/runs-page";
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

const newRunRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/new",
  component: NewRunPage,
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

const routeTree = rootRoute.addChildren([
  indexRoute,
  runsRoute,
  runRoute,
  newRunRoute,
  targetsRoute,
  settingsRoute,
]);

export function createAppRouter() {
  return createRouter({ routeTree, defaultPreload: "intent", scrollRestoration: true });
}

declare module "@tanstack/react-router" {
  interface Register {
    router: ReturnType<typeof createAppRouter>;
  }
}
