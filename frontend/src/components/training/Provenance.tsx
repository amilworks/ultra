import type { GateGuardrailsWire } from "@/types";
import { formatTimestamp, shortHash } from "./format";

/** When the comparison ran, against which test images, and where the full report is. */
export function Provenance({ guardrails, testSet }: { guardrails: GateGuardrailsWire; testSet: string }) {
  return (
    <p className="text-caption text-muted-foreground">
      Compared {formatTimestamp(guardrails.benchmarked_at)} on {testSet}
      {guardrails.gold_set_content_hash ? ` (${shortHash(guardrails.gold_set_content_hash)})` : ""}
      {guardrails.report_uri ? (
        <>
          {" · "}
          <a className="py-4 underline underline-offset-2" href={guardrails.report_uri} target="_blank" rel="noreferrer">
            Full report
          </a>
        </>
      ) : null}
    </p>
  );
}
