/** What stands in for the picture when there is none at all. */
import { Button } from "@/components/ui/button";
import { Problem } from "@/components/ui/problem";
import { keepFocusNear } from "@/hooks/use-return-focus";
import type { StageProblem as LensProblem } from "../session/controller";

/** What the other viewer is called, for most files. */
export const PREVIOUS = "the previous viewer";

/** Or another viewer has stopped in the middle of its work. */
type Kind = LensProblem | "broken";

const TITLES: Record<Kind, string> = {
  unavailable: "This file couldn’t be opened",
  "signed-out": "Your session has ended",
  "not-found": "This file is not here, or not shared with you",
  download: "The viewer couldn’t be loaded",
  unstable: "The picture stopped working",
  broken: "The viewer stopped working",
};

export function StageProblem({
  problem,
  onRetry,
  onUsePrevious,
  previousName = PREVIOUS,
}: {
  problem: Kind;
  onRetry: () => void;
  onUsePrevious: (() => void) | null;
  previousName?: string;
}) {
  const actions = (
    <>
      {problem === "signed-out" ? (
        <Button asChild variant="outline">
          <a href="/" target="_blank" rel="noreferrer">
            Sign in again
          </a>
        </Button>
      ) : (
        <Button
          type="button"
          variant="outline"
          onClick={(event) => {
            keepFocusNear(event.currentTarget);
            onRetry();
          }}
        >
          Try again
        </Button>
      )}
      {problem === "unstable" && onUsePrevious ? (
        <Button type="button" variant="ghost" onClick={onUsePrevious}>
          Use {previousName}
        </Button>
      ) : null}
    </>
  );
  return (
    <Problem
      className="viewer-problem"
      title={TITLES[problem]}
      actions={problem === "not-found" ? null : actions}
    />
  );
}
