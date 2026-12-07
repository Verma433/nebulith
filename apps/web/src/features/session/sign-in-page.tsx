import { KeyRound, Loader2, LogIn } from "lucide-react";
import { type FormEvent, useEffect, useState } from "react";
import { LogoMark } from "@/components/logo";
import { Button } from "@/components/ui/button";
import { buttonClass } from "@/components/ui/button-styles";
import { Callout } from "@/components/ui/callout";
import { Input, Select } from "@/components/ui/input";
import { useConnection } from "@/features/connection/store";
import { createApiClient, unwrap } from "@/lib/api/client";
import { ApiError, errorMessage } from "@/lib/api/errors";
import type { SessionInfo, SignInProvider } from "@/lib/api/types";

const LOCAL = "";
const WRONG_PASSWORD = "invalid username or password";

export function startUrl(provider: string, next: string): string {
  return `/api/v1/auth/sso/${encodeURIComponent(provider)}/start?next=${encodeURIComponent(next)}`;
}

export function SignInPage() {
  const signIn = useConnection((state) => state.signIn);
  const [options, setOptions] = useState<SessionInfo | null>(null);
  const [provider, setProvider] = useState<string | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const client = createApiClient({ baseUrl: "", token: null });
    unwrap(client.GET("/api/v1/auth/session"))
      .then(setOptions)
      .catch(() => setOptions(null));
  }, []);

  const providers = options?.providers ?? [];
  const redirecting = providers.filter((item) => item.kind !== "ldap");
  const directories = providers.filter((item) => item.kind === "ldap");
  const passwordLogin = options?.password_login ?? true;
  const choices: { id: string; label: string }[] = [
    ...(passwordLogin ? [{ id: LOCAL, label: "Nebulith account" }] : []),
    ...directories,
  ];
  const chosen = provider ?? choices[0]?.id ?? LOCAL;
  const next = `${window.location.pathname}${window.location.search}`;

  async function submit(event: FormEvent) {
    event.preventDefault();
    setPending(true);
    setError(null);
    try {
      const client = createApiClient({ baseUrl: "", token: null });
      const session = await unwrap(
        client.POST("/api/v1/auth/login", {
          body: { username: username.trim(), password, provider: chosen || null },
        }),
      );
      if (session.csrf_token) signIn(session.csrf_token);
    } catch (cause) {
      setError(signInError(cause));
      setPassword("");
    } finally {
      setPending(false);
    }
  }

  return (
    <main className="flex min-h-full items-center justify-center p-6">
      <div className="w-full max-w-sm">
        <div className="mb-8 flex flex-col items-center text-center">
          <LogoMark className="size-12" />
          <h1 className="mt-4 text-xl font-semibold tracking-tight">Sign in to Nebulith</h1>
          <p className="mt-1 text-sm text-muted">
            {redirecting.length > 0
              ? "Use your organization's sign-in or the account your administrator gave you."
              : "Use the account your administrator gave you."}
          </p>
        </div>
        <div className="space-y-4 rounded-xl border border-line bg-surface p-5 shadow-sm">
          {redirecting.length > 0 && (
            <div className="space-y-2">
              {redirecting.map((item) => (
                <ProviderButton key={item.id} provider={item} next={next} />
              ))}
            </div>
          )}
          {redirecting.length > 0 && choices.length > 0 && (
            <div className="flex items-center gap-3 text-xs text-faint">
              <span className="h-px flex-1 bg-line" />
              or
              <span className="h-px flex-1 bg-line" />
            </div>
          )}
          {choices.length > 0 && (
            <form onSubmit={submit} className="space-y-4">
              {choices.length > 1 && (
                <div className="space-y-1.5">
                  <label htmlFor="provider" className="text-sm font-medium">
                    Sign in with
                  </label>
                  <Select
                    id="provider"
                    value={chosen}
                    onChange={(event) => setProvider(event.target.value)}
                  >
                    {choices.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.label}
                      </option>
                    ))}
                  </Select>
                </div>
              )}
              <div className="space-y-1.5">
                <label htmlFor="username" className="text-sm font-medium">
                  Username
                </label>
                <Input
                  id="username"
                  autoComplete="username"
                  autoCapitalize="none"
                  spellCheck={false}
                  value={username}
                  onChange={(event) => setUsername(event.target.value)}
                  required
                />
              </div>
              <div className="space-y-1.5">
                <label htmlFor="password" className="text-sm font-medium">
                  Password
                </label>
                <Input
                  id="password"
                  type="password"
                  autoComplete="current-password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  required
                />
              </div>
              {error && (
                <Callout tone="bad" title="Not signed in">
                  {error}
                </Callout>
              )}
              <Button
                type="submit"
                variant="primary"
                className="w-full justify-center"
                disabled={pending || !username.trim() || !password}
              >
                {pending ? <Loader2 className="animate-spin" /> : <LogIn />}
                Sign in
              </Button>
            </form>
          )}
        </div>
      </div>
    </main>
  );
}

function ProviderButton({ provider, next }: { provider: SignInProvider; next: string }) {
  return (
    <a
      href={startUrl(provider.id, next)}
      className={buttonClass("secondary", "md", "w-full justify-center")}
    >
      <KeyRound />
      Continue with {provider.label}
    </a>
  );
}

function signInError(cause: unknown): string {
  if (cause instanceof ApiError) {
    if (cause.status === 401) {
      if (cause.detail === WRONG_PASSWORD) return "The username or password is wrong.";
      if (typeof cause.detail === "string") return cause.detail;
    }
    if (cause.status === 429) return "Too many failed attempts. Try again in 15 minutes.";
  }
  return errorMessage(cause);
}
