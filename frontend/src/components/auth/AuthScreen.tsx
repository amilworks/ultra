import { useId, useMemo, useState, type FormEvent, type ReactNode } from "react";
import { ArrowUpRightIcon } from "lucide-react";

import { BrandWordmark } from "@/components/BrandWordmark";
import { BisqueMarkIcon } from "@/components/icons/BisqueMarkIcon";
import { Button } from "@/components/ui/button";
import { Field } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useActionFocus } from "@/hooks/use-action-focus";

type AuthMode = "login" | "guest";

type AuthScreenProps = {
  authProvider?: "local" | "workos";
  bisqueRoot: string;
  bisqueHomeUrl?: string;
  loading: boolean;
  allowGuest?: boolean;
  errorMessage?: string | null;
  statusMessage?: string | null;
  onAuthenticate: (payload: { username: string; password: string }) => Promise<void>;
  onStartHostedAuth?: () => Promise<void>;
  onRequestAccount: (payload: {
    name: string;
    email: string;
    affiliation: string;
  }) => Promise<void> | void;
};

const hostFromUrl = (value: string): string => {
  try {
    return new URL(value).host;
  } catch {
    return value;
  }
};

export function AuthScreen({
  authProvider = "local",
  bisqueRoot,
  bisqueHomeUrl,
  loading,
  allowGuest = true,
  errorMessage,
  statusMessage,
  onAuthenticate,
  onStartHostedAuth,
  onRequestAccount,
}: AuthScreenProps) {
  const panelId = useId();
  const [mode, setMode] = useState<AuthMode>("login");
  // The fields are off while the service answers. After a refusal the person is back where they pressed Enter.
  const startedBy = useActionFocus(loading);
  // What the service was last asked, so its answer stays with the form that asked.
  const [askedMode, setAskedMode] = useState<AuthMode>("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [guestName, setGuestName] = useState("");
  const [guestEmail, setGuestEmail] = useState("");
  const [guestAffiliation, setGuestAffiliation] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);
  const bisqueHost = useMemo(() => hostFromUrl(bisqueRoot), [bisqueRoot]);
  const bisqueHomeHref = useMemo(() => {
    const explicit = String(bisqueHomeUrl ?? "").trim();
    if (explicit) {
      return explicit;
    }
    return `${bisqueRoot}/client_service/`;
  }, [bisqueHomeUrl, bisqueRoot]);
  const hostedAuth = authProvider === "workos";
  const canRequestAccount = allowGuest && !hostedAuth;
  const effectiveMode: AuthMode = canRequestAccount ? mode : "login";
  const requestingAccount = effectiveMode === "guest";
  const visibleLocalError = effectiveMode === mode ? localError : null;

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    startedBy();
    if (hostedAuth) {
      setLocalError(null);
      try {
        await onStartHostedAuth?.();
      } catch {
        // Parent component exposes API error state.
      }
      return;
    }
    if (requestingAccount) {
      const nextName = guestName.trim();
      const nextEmail = guestEmail.trim();
      const nextAffiliation = guestAffiliation.trim();
      if (!nextName || !nextEmail || !nextAffiliation) {
        setLocalError("Name, email, and affiliation are required.");
        return;
      }
      setLocalError(null);
      setAskedMode("guest");
      try {
        await onRequestAccount({
          name: nextName,
          email: nextEmail,
          affiliation: nextAffiliation,
        });
      } catch {
        // Parent component exposes API error state.
      }
      return;
    }

    const nextUsername = username.trim();
    const nextPassword = password.trim();
    if (!nextUsername || !nextPassword) {
      setLocalError("Username and password are required.");
      return;
    }
    setLocalError(null);
    setAskedMode("login");
    try {
      await onAuthenticate({ username: nextUsername, password: nextPassword });
    } catch {
      // Parent component exposes API error state.
    }
  };

  // One line says what is missing; a refusal from the service also says what was being tried.
  let outcome: ReactNode = null;
  if (visibleLocalError) {
    outcome = <Problem title={visibleLocalError} />;
  } else if (errorMessage && askedMode === effectiveMode) {
    outcome = (
      <Problem title={requestingAccount ? "Couldn’t send your request" : "Couldn’t sign in"}>
        {errorMessage}
      </Problem>
    );
  } else if (statusMessage) {
    outcome = <Notice>{statusMessage}</Notice>;
  }

  const form = (
    <form className="auth-form grid gap-4" onSubmit={handleSubmit}>
      {hostedAuth ? null : requestingAccount ? (
        <>
          <Field label="Name" htmlFor="guest-name">
            <Input
              id="guest-name"
              autoComplete="name"
              placeholder="Your full name"
              value={guestName}
              onChange={(event) => setGuestName(event.target.value)}
              disabled={loading}
            />
          </Field>
          <Field label="Email" htmlFor="guest-email">
            <Input
              id="guest-email"
              type="email"
              autoComplete="email"
              placeholder="you@institution.edu"
              value={guestEmail}
              onChange={(event) => setGuestEmail(event.target.value)}
              disabled={loading}
            />
          </Field>
          <Field label="Affiliation" htmlFor="guest-affiliation">
            <Input
              id="guest-affiliation"
              autoComplete="organization"
              placeholder="Your lab, company or university"
              value={guestAffiliation}
              onChange={(event) => setGuestAffiliation(event.target.value)}
              disabled={loading}
            />
          </Field>
        </>
      ) : (
        <>
          <Field label="Username" htmlFor="bisque-username">
            <Input
              id="bisque-username"
              autoComplete="username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              disabled={loading}
            />
          </Field>
          <Field label="Password" htmlFor="bisque-password">
            <Input
              id="bisque-password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              disabled={loading}
            />
          </Field>
        </>
      )}

      {outcome}

      <Button type="submit" disabled={loading} className="w-full">
        {hostedAuth
          ? loading
            ? "Opening sign in…"
            : "Sign in with WorkOS"
          : requestingAccount
            ? loading
              ? "Sending request…"
              : "Request an account"
            : loading
              ? "Signing in…"
              : "Sign in"}
      </Button>
    </form>
  );

  return (
    <main className="auth-screen grid min-h-svh bg-background text-foreground lg:grid-cols-2">
      <section className="auth-screen-hero m-3 hidden flex-col justify-between rounded-panel p-8 lg:flex">
        <div className="auth-screen-logo flex items-center gap-2 text-action">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-row bg-(--glass-hover)">
            <BisqueMarkIcon className="size-5" />
          </span>
          <BrandWordmark />
        </div>
        <div className="grid max-w-(--frame-list) justify-items-start gap-2">
          <h2 className="text-display">Build the future</h2>
          <p className="text-body">
            Sign in to bring your BisQue data, uploads, browsing, and tool calls into one
            workspace.
          </p>
          <a
            href={bisqueHomeHref}
            target="_blank"
            rel="noreferrer"
            className="mt-2 inline-flex items-center gap-1 rounded-mark text-action underline-offset-4 hover:underline focus-visible:outline-(--on-glass)"
          >
            Open {bisqueHost}
            <ArrowUpRightIcon aria-hidden="true" className="size-4" />
          </a>
        </div>
      </section>

      <section className="grid content-start justify-items-center px-6 pt-12 pb-[max(var(--spacing)*6,env(safe-area-inset-bottom,0px))] max-md:px-4 max-md:pt-[max(var(--spacing)*8,env(safe-area-inset-top,0px))] md:content-center md:pt-6">
        <div className="grid w-full max-w-sm gap-5">
          <div className="flex items-center gap-2 text-action lg:hidden">
            <span className="flex size-8 shrink-0 items-center justify-center rounded-row bg-(--fill-1) text-primary">
              <BisqueMarkIcon className="size-5" />
            </span>
            <BrandWordmark />
          </div>
          <div className="grid gap-1">
            <h1 className="text-title">
              {requestingAccount ? "Request an account" : "Sign in to Ultra"}
            </h1>
            <p className="text-body text-muted-foreground">
              {hostedAuth
                ? "Use your organization account."
                : requestingAccount
                  ? "Share your name, email, and affiliation so an administrator can review access."
                  : "Use your BisQue username and password."}
            </p>
          </div>
          {canRequestAccount ? (
            <Tabs
              className="grid gap-5"
              value={mode}
              onValueChange={(value) => {
                setMode(value as AuthMode);
                setLocalError(null);
              }}
            >
              <TabsList
                variant="segment"
                className="grid w-full grid-cols-2"
                aria-label="Authentication mode"
              >
                {/* Both change the one panel below, so both name it. */}
                <TabsTrigger value="login" aria-controls={panelId}>
                  Sign in
                </TabsTrigger>
                <TabsTrigger value="guest" aria-controls={panelId}>
                  Request an account
                </TabsTrigger>
              </TabsList>
              {/* The first field is the next stop after the segment, not the panel around it. */}
              <TabsContent id={panelId} value={mode} tabIndex={-1}>
                {form}
              </TabsContent>
            </Tabs>
          ) : (
            form
          )}
        </div>
      </section>
    </main>
  );
}
