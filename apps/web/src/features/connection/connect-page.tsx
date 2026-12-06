import { KeyRound, Loader2 } from "lucide-react";
import { type FormEvent, useState } from "react";
import { LogoMark } from "@/components/logo";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Input } from "@/components/ui/input";
import { createApiClient, unwrap } from "@/lib/api/client";
import { errorMessage } from "@/lib/api/errors";
import { useConnection } from "./store";

export function ConnectPage() {
  const connect = useConnection((state) => state.connect);
  const [baseUrl, setBaseUrl] = useState(window.location.origin);
  const [token, setToken] = useState("");
  const [remember, setRemember] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    const connection = { baseUrl: baseUrl.replace(/\/+$/, ""), token: token.trim() };
    setPending(true);
    setError(null);
    try {
      await unwrap(createApiClient(connection).GET("/api/v1/targets"));
      connect(connection, remember);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setPending(false);
    }
  }

  return (
    <main className="flex min-h-full items-center justify-center p-6">
      <div className="w-full max-w-sm">
        <div className="mb-8 flex flex-col items-center text-center">
          <LogoMark className="size-12" />
          <h1 className="mt-4 text-xl font-semibold tracking-tight">Connect to Nebulith</h1>
          <p className="mt-1 text-sm text-muted">
            Enter the access token that <code className="font-mono text-xs">nebulith serve</code>{" "}
            printed when it started.
          </p>
        </div>
        <form
          onSubmit={submit}
          className="space-y-4 rounded-xl border border-line bg-surface p-5 shadow-sm"
        >
          <div className="space-y-1.5">
            <label htmlFor="server" className="text-sm font-medium">
              Server
            </label>
            <Input
              id="server"
              value={baseUrl}
              onChange={(event) => setBaseUrl(event.target.value)}
              spellCheck={false}
            />
          </div>
          <div className="space-y-1.5">
            <label htmlFor="token" className="text-sm font-medium">
              Access token
            </label>
            <Input
              id="token"
              type="password"
              autoComplete="off"
              value={token}
              onChange={(event) => setToken(event.target.value)}
              required
            />
          </div>
          <label className="flex items-center gap-2 text-sm text-muted">
            <input
              type="checkbox"
              className="accent-[var(--accent)]"
              checked={remember}
              onChange={(event) => setRemember(event.target.checked)}
            />
            Remember on this device
          </label>
          {error && (
            <Callout tone="bad" title="Could not connect">
              {error}
            </Callout>
          )}
          <Button
            type="submit"
            variant="primary"
            className="w-full justify-center"
            disabled={pending || !token.trim()}
          >
            {pending ? <Loader2 className="animate-spin" /> : <KeyRound />}
            Connect
          </Button>
        </form>
      </div>
    </main>
  );
}
