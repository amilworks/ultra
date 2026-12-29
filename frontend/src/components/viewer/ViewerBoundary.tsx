/** Keeps a viewer that breaks from taking anything with it but its own place. */
import type { ReactNode } from "react";

import { ErrorBoundary } from "@/components/ErrorBoundary";
import { StageProblem } from "@/lens/shell/StageProblem";
import { isChunkLoadError } from "@/lib/client-diagnostics";

export function ViewerBoundary({
  resetKeys,
  problem,
  onUsePrevious,
  previousName,
  children,
}: {
  /** The viewer is tried again when one of them changes, such as the name of the file. */
  resetKeys: ReadonlyArray<unknown>;
  problem: "unstable" | "broken";
  onUsePrevious: (() => void) | null;
  previousName?: string;
  children: ReactNode;
}) {
  return (
    <ErrorBoundary
      source="viewer"
      resetKeys={resetKeys}
      fallback={({ error, reset }) => {
        const isMissing = isChunkLoadError(error);
        return (
          <div className="viewer-panes">
            <StageProblem
              problem={isMissing ? "download" : problem}
              // A browser does not ask again for code that it could not load.
              onRetry={isMissing ? () => window.location.reload() : reset}
              onUsePrevious={onUsePrevious}
              previousName={previousName}
            />
          </div>
        );
      }}
    >
      {children}
    </ErrorBoundary>
  );
}
