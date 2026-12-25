import type { ReactNode } from "react";

import { BisqueMarkIcon } from "@/components/icons/BisqueMarkIcon";
import { Button } from "@/components/ui/button";
import { LoadingWords } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";

type WorkOSRedirectScreenProps = {
  checking: boolean;
  loading: boolean;
  errorMessage?: string | null;
  statusMessage?: string | null;
  onRetry: () => Promise<void> | void;
};

/* The mark on an empty page. It is on screen for a moment at every start, so it says nothing until there is
   something to say. */
function SignedOutPage({ children }: { children: ReactNode }) {
  return (
    <main className="grid min-h-svh place-items-center bg-background p-6 text-foreground">
      <section className="flex w-full max-w-sm flex-col items-center gap-4">
        <span className="flex size-10 shrink-0 items-center justify-center rounded-row bg-(--fill-1) text-primary">
          <BisqueMarkIcon className="size-6" />
        </span>
        {children}
      </section>
    </main>
  );
}

export function WorkOSRedirectScreen({
  checking,
  loading,
  errorMessage,
  statusMessage,
  onRetry,
}: WorkOSRedirectScreenProps) {
  const retry =
    !checking && !loading ? (
      <Button type="button" variant="secondary" onClick={() => void onRetry()}>
        Try again
      </Button>
    ) : null;
  let content: ReactNode;
  if (checking) {
    content = <LoadingWords key="checking">Checking your session…</LoadingWords>;
  } else if (statusMessage) {
    content = (
      <>
        <div role="status" className="grid gap-1 text-center">
          <h1 className="text-heading">Account not yet available</h1>
          <p className="text-body text-balance text-muted-foreground">{statusMessage}</p>
        </div>
        {retry}
      </>
    );
  } else if (errorMessage) {
    content = (
      <Problem title="Unable to open WorkOS" actions={retry}>
        {errorMessage}
      </Problem>
    );
  } else {
    content = <LoadingWords key="opening">Opening sign in…</LoadingWords>;
  }
  return <SignedOutPage>{content}</SignedOutPage>;
}

export function AuthScreenLoadingFallback() {
  return (
    <SignedOutPage>
      <LoadingWords>Opening sign in…</LoadingWords>
    </SignedOutPage>
  );
}
