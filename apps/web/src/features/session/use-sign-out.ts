import { useConnection } from "@/features/connection/store";
import { useSignOut as useSignOutRequest } from "@/lib/api/account-hooks";

export function useSignOut() {
  const request = useSignOutRequest();
  const disconnect = useConnection((state) => state.disconnect);
  return {
    pending: request.isPending,
    signOut: () => request.mutate(undefined, { onSettled: disconnect }),
  };
}
