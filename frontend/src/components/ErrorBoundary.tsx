import { Component, type ErrorInfo, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Problem } from "@/components/ui/problem";
import { reportClientError, type ClientErrorSource } from "@/lib/client-diagnostics";

type FallbackArgs = {
  error: Error;
  reset: () => void;
};

type ErrorBoundaryProps = {
  children: ReactNode;
  /** Custom fallback; defaults to a Problem in the place of what failed. */
  fallback?: (args: FallbackArgs) => ReactNode;
  /** When any value here changes, a caught error is cleared and children re-render. */
  resetKeys?: ReadonlyArray<unknown>;
  /** Diagnostics label for where this boundary lives. */
  source?: ClientErrorSource;
  onError?: (error: Error, info: ErrorInfo) => void;
};

type ErrorBoundaryState = {
  error: Error | null;
};

const keysChanged = (
  previous: ReadonlyArray<unknown> | undefined,
  next: ReadonlyArray<unknown> | undefined
): boolean => {
  if (previous === next) {
    return false;
  }
  if (!previous || !next || previous.length !== next.length) {
    return true;
  }
  return previous.some((value, index) => !Object.is(value, next[index]));
};

/**
 * Contains render-time throws to a subtree instead of letting them reach the
 * single top-level boundary (which replaces the entire app). A failed message
 * or lazy chunk degrades to a small inline notice while the rest of the UI —
 * the transcript, the composer, navigation — stays alive and usable.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: unknown): ErrorBoundaryState {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  componentDidCatch(error: unknown, info: ErrorInfo): void {
    const normalized = error instanceof Error ? error : new Error(String(error));
    reportClientError(normalized, {
      source: this.props.source ?? "error-boundary",
      componentStack: info.componentStack ?? undefined,
    });
    this.props.onError?.(normalized, info);
  }

  componentDidUpdate(previousProps: ErrorBoundaryProps): void {
    if (this.state.error && keysChanged(previousProps.resetKeys, this.props.resetKeys)) {
      this.reset();
    }
  }

  reset = (): void => {
    this.setState({ error: null });
  };

  render(): ReactNode {
    const { error } = this.state;
    if (!error) {
      return this.props.children;
    }
    if (this.props.fallback) {
      return this.props.fallback({ error, reset: this.reset });
    }
    return <InlineErrorFallback />;
  }
}

function InlineErrorFallback(): ReactNode {
  return (
    <Problem
      className="my-2"
      title="Couldn’t show this part"
      actions={<ReloadButton />}
    >
      The rest of your conversation is unaffected.
    </Problem>
  );
}

/** For the boundary around the whole app, where there is nothing left to go on with. */
export function AppErrorScreen({ error }: { error: Error }): ReactNode {
  return (
    <main className="grid min-h-svh place-items-center bg-background p-6 text-foreground">
      <Problem
        className="w-full max-w-sm"
        title="Couldn’t show Ultra"
        actions={<ReloadButton />}
        details={error.message}
      >
        Reload to pick up where you left off.
      </Problem>
    </main>
  );
}

function ReloadButton(): ReactNode {
  return (
    <Button type="button" variant="secondary" onClick={() => window.location.reload()}>
      Reload
    </Button>
  );
}
