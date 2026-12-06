import { useEffect, useMemo, useSyncExternalStore } from "react";
import { useApi } from "@/features/connection/api-context";
import { RunStream, type StreamSnapshot } from "./stream";

export function useRunStream(runId: string): StreamSnapshot {
  const { connection } = useApi();
  const stream = useMemo(() => new RunStream(connection, runId), [connection, runId]);
  useEffect(() => {
    stream.start();
    return () => stream.stop();
  }, [stream]);
  return useSyncExternalStore(stream.subscribe, stream.getSnapshot);
}
