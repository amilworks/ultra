// The result of a comparison, in three layers: the conclusion, what was checked in plain words, and the
// numbers. The numbers start open when it failed, because that is when someone asks why.

import { Button } from "@/components/ui/button";
import { Status } from "@/components/ui/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import {
  groupVerdict,
  normalizeGateClauses,
  verdictSentence,
  type GateClause,
  type TrainingPhaseState,
} from "@/features/training/state";
import type { GateGuardrailsWire, TrainingModelStatus } from "@/types";
import { Fold } from "./Fold";
import { formatMetric, plainText, sentence } from "./format";
import { Provenance } from "./Provenance";
import { Caveat, Step } from "./Step";
import { TorchCaveat } from "./TorchCaveat";

function Outcome({ outcome }: { outcome: GateClause["outcome"] }) {
  if (outcome === "failed") return <Status tone="bad">Failed</Status>;
  return <Status>{outcome === "passed" ? "Passed" : "Not checked"}</Status>;
}

export function GateBVerdict({
  state,
  status,
  guardrails,
  testSet,
  heldOutPending,
  isAdmin,
  busy,
  onPromote,
  onDismiss,
  onRerunBenchmark,
}: {
  state: TrainingPhaseState;
  status: TrainingModelStatus;
  guardrails: GateGuardrailsWire;
  testSet: string;
  heldOutPending: boolean;
  isAdmin: boolean;
  busy: boolean;
  onPromote: () => void;
  onDismiss: () => void;
  onRerunBenchmark: () => void;
}) {
  const gate = normalizeGateClauses(guardrails);
  const groups = groupVerdict(gate);
  const failed = state.phase === "candidate-failed";

  return (
    <div className="grid gap-4" data-phase={state.phase}>
      <Step
        title={failed ? "The new version didn’t pass" : "The new version passed"}
        actions={
          <>
            <Button variant="ghost" disabled={busy} onClick={onDismiss}>
              Set this version aside
            </Button>
            {isAdmin && state.primary === "promote-canary" ? (
              <Button disabled={busy} onClick={onPromote}>
                Start live trial
              </Button>
            ) : failed ? (
              <Button variant="outline" disabled={busy} onClick={onRerunBenchmark}>
                Compare again
              </Button>
            ) : null}
          </>
        }
      >
        <p className="[overflow-wrap:anywhere]">
          {verdictSentence(state.candidate?.version_id ?? "The new version", gate, testSet)}
        </p>
        <p>
          {failed
            ? "Your current version stays in use."
            : state.servesBuiltInOnly
              ? "New versions aren’t used on this server yet, so a live trial can’t start."
              : state.canarySuppressesPromote
                ? "The live trial that is running has to finish before another can start."
                : `${isAdmin ? "Try" : "An admin can try"} it on a small share of live requests before switching everyone.`}
        </p>
      </Step>

      <ul className="grid max-w-(--frame-reading)">
        {groups.map((group) => (
          <li
            key={group.label}
            data-outcome={group.outcome}
            className="flex min-h-(--control-lg) items-baseline justify-between gap-4 border-b border-line py-3 text-body last:border-0"
          >
            <span className="grid gap-1">
              {plainText(group.label)}
              {group.outcome === "failed"
                ? group.reasons.filter((reason) => reason !== group.label).map((reason) => (
                    <span key={reason} className="text-small text-ink-secondary">
                      {sentence(reason)}
                    </span>
                  ))
                : null}
            </span>
            <Outcome outcome={group.outcome} />
          </li>
        ))}
      </ul>

      {!failed && heldOutPending ? (
        <Caveat title="Not checked on a new survey">
          There are no labeled images yet from a survey this model hasn’t seen. This check starts on its own once
          there are.
        </Caveat>
      ) : null}
      {failed ? null : <TorchCaveat version={state.candidate} status={status} />}

      {gate.degraded ? (
        <p className="text-small text-muted-foreground">Compare again to see the numbers.</p>
      ) : (
        <Fold title="See the numbers" defaultOpen={failed}>
          <Table containerClassName="max-w-(--frame-reading)">
            <TableHeader>
              <TableRow>
                <TableHead>Check</TableHead>
                <TableHead numeric>New</TableHead>
                <TableHead numeric>Current</TableHead>
                <TableHead numeric>Allowed</TableHead>
                <TableHead className="w-28">Result</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {gate.clauses.map((clause) => (
                <TableRow key={clause.key + clause.metricPath}>
                  <TableCell className="min-w-48 py-2">
                    {plainText(clause.label)}
                    {/* A failed check already says why, in the list above. */}
                    {clause.reason && clause.outcome !== "failed" ? (
                      <span className="block text-caption text-muted-foreground">{sentence(clause.reason)}</span>
                    ) : null}
                  </TableCell>
                  <TableCell numeric>{formatMetric(clause.candidate)}</TableCell>
                  <TableCell numeric>{formatMetric(clause.active)}</TableCell>
                  <TableCell numeric className="whitespace-nowrap">
                    {clause.tolerance}
                  </TableCell>
                  <TableCell>
                    <Outcome outcome={clause.outcome} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <Provenance guardrails={guardrails} testSet={testSet} />
        </Fold>
      )}
    </div>
  );
}
