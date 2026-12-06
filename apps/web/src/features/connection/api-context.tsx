import { createContext, type ReactNode, useContext, useMemo } from "react";
import { type ApiClient, type Connection, createApiClient } from "@/lib/api/client";

interface ApiContextValue {
  client: ApiClient;
  connection: Connection;
}

const ApiContext = createContext<ApiContextValue | null>(null);

export function ApiProvider({
  connection,
  children,
}: {
  connection: Connection;
  children: ReactNode;
}) {
  const value = useMemo(() => ({ client: createApiClient(connection), connection }), [connection]);
  return <ApiContext.Provider value={value}>{children}</ApiContext.Provider>;
}

export function useApi(): ApiContextValue {
  const value = useContext(ApiContext);
  if (!value) throw new Error("useApi must be used inside ApiProvider");
  return value;
}
