import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";

type AssistantTurnRecoveryProps = {
  status: "stopped" | "failed";
  /** Whether part of an answer stands above this. */
  hasAnswer: boolean;
  /** The server's own words, kept under Details. */
  errorReason?: string;
  /** The files did not get through, so no answer was asked for. */
  uploadFailed?: boolean;
  /** They did not outlive the page they were added on. */
  filesGone?: boolean;
  onRetry: () => void;
  onEdit: () => void;
};

/* Where an answer should have been. Failing is a problem with a way out; stopping was the person's own
   choice, so it is one grey line. Both are announced politely: a chat opened a week later must not
   interrupt with them. */
export function AssistantTurnRecovery({
  status,
  hasAnswer,
  errorReason,
  uploadFailed = false,
  filesGone = false,
  onRetry,
  onEdit,
}: AssistantTurnRecoveryProps) {
  if (status === "stopped") {
    return (
      <Notice
        aria-live="polite"
        className="-mr-3"
        action={
          <>
            <Button type="button" variant="ghost" onClick={onRetry}>
              Try again
            </Button>
            <Button type="button" variant="ghost" onClick={onEdit}>
              Edit question
            </Button>
          </>
        }
      >
        You stopped this answer.
      </Notice>
    );
  }
  return (
    <Problem
      role="status"
      aria-live="polite"
      className="mt-2"
      title={uploadFailed ? "Couldn’t upload your files" : "Ultra couldn’t finish this answer"}
      details={errorReason}
      actions={
        <>
          <Button type="button" variant="outline" onClick={onRetry}>
            Try again
          </Button>
          <Button type="button" variant="ghost" className="text-foreground" onClick={onEdit}>
            Edit question
          </Button>
        </>
      }
    >
      {uploadFailed
        ? filesGone
          ? "Your message was kept, but not the files. Attach them again, then try again."
          : "Your message was kept. Try again, or change the question first."
        : hasAnswer
          ? "It stopped partway. Try again for a complete answer, or change the question first."
          : "It stopped before it wrote anything. Try again, or change the question first."}
    </Problem>
  );
}
