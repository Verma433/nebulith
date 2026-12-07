import { MutationCache, QueryCache, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { RouterProvider } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import { LogoMark } from "@/components/logo";
import { ApiProvider } from "@/features/connection/api-context";
import { ConnectPage } from "@/features/connection/connect-page";
import { useConnection } from "@/features/connection/store";
import { SignInPage } from "@/features/session/sign-in-page";
import { applyTheme, useTheme } from "@/features/theme/store";
import { ApiError } from "@/lib/api/errors";
import { createAppRouter } from "./router";

function onError(error: unknown) {
  if (error instanceof ApiError && error.unauthorized) useConnection.getState().disconnect();
}

function createQueryClient() {
  return new QueryClient({
    queryCache: new QueryCache({ onError }),
    mutationCache: new MutationCache({ onError }),
    defaultOptions: {
      queries: {
        retry: (failures, error) =>
          !(error instanceof ApiError && error.status < 500) && failures < 2,
        refetchOnWindowFocus: false,
      },
    },
  });
}

export function App() {
  const preference = useTheme((state) => state.preference);
  const { status, connection, resolve } = useConnection();
  const [router] = useState(createAppRouter);
  const queryClient = useMemo(() => (connection ? createQueryClient() : null), [connection]);

  useEffect(() => applyTheme(preference), [preference]);
  useEffect(() => {
    void resolve();
  }, [resolve]);

  if (status === "resolving") {
    return (
      <div className="flex h-full items-center justify-center">
        <LogoMark className="size-10 animate-pulse" />
      </div>
    );
  }
  if (status === "signin") return <SignInPage />;
  if (!connection || !queryClient) return <ConnectPage />;

  return (
    <ApiProvider connection={connection}>
      <QueryClientProvider client={queryClient}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </ApiProvider>
  );
}
