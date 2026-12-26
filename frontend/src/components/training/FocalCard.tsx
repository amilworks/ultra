// The one thing to do now. At rest it is a line with the number that is still missing; when something
// needs a decision, or is running, it is that thing and its one primary button.

import type { ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import { Status } from "@/components/ui/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { deriveBindingConstraint, type TrainingPhaseState } from "@/features/training/state";
import type { GateGuardrailsWire, TrainingModelStatus, TrainingRunningFinetune } from "@/types";
import { Fold } from "./Fold";
import { formatCount, formatMetric, formatTimestamp, plainText } from "./format";
import { GateBVerdict } from "./GateBVerdict";
import { Provenance } from "./Provenance";
import { Caveat, Step } from "./Step";
import { TorchCaveat } from "./TorchCaveat";

const testSetLabel = (status: TrainingModelStatus): string => {
  const version = status.gold?.gold_set_version;
  return version ? `test set v${version}` : "the test images";
};

/** Training as it runs: how far along, and the best score so far. */
export function FinetuneProgress({ finetune }: { finetune: TrainingRunningFinetune | null | undefined }) {
  const total = Math.trunc(finetune?.total ?? 0);
  if (!finetune || total <= 0) return null;
  const completed = Math.max(0, Math.trunc(finetune.completed ?? 0));
  return (
    <Progress
      className="max-w-(--frame-reading)"
      label={finetune.message?.trim() || `Epoch ${completed} of ${total}`}
      detail={typeof finetune.map50 === "number" ? `Best mAP50 ${formatMetric(finetune.map50)}` : undefined}
      value={completed}
      max={total}
    />
  );
}

function TrainingNeeds({ status, goldOk }: { status: TrainingModelStatus; goldOk: boolean | null }) {
  const counts = (status.retrain_gate_counts ?? {}) as Record<string, unknown>;
  const thresholds = (status.retrain_gate_thresholds ?? {}) as Record<string, unknown>;
  const rows: Array<{ label: string; have: number; needed: number | null }> = [];
  const push = (label: string, have: number, needed: number) =>
    rows.push({ label, have, needed: Number.isFinite(needed) ? needed : null });

  push("New reviewed images", Number(counts.reviewed_images ?? 0), Number(thresholds.min_reviewed));
  push("New labels", Number(counts.total_objects ?? 0), Number(thresholds.min_new_objects));
  const perClassNeeded = thresholds.min_per_class_objects;
  if (perClassNeeded && typeof perClassNeeded === "object") {
    const perClassCounts = (counts.per_class ?? {}) as Record<string, unknown>;
    for (const [name, needed] of Object.entries(perClassNeeded as Record<string, unknown>)) {
      if (Number.isFinite(Number(needed)))
        push(`New ${name.replace(/_/g, " ")} labels`, Number(perClassCounts[name] ?? 0), Number(needed));
    }
  }
  const state = (met: boolean) => <Status tone={met ? "done" : "quiet"}>{met ? "Ready" : "Not yet"}</Status>;

  return (
    <Table containerClassName="max-w-(--frame-reading)">
      <TableHeader>
        <TableRow>
          <TableHead>Training needs</TableHead>
          <TableHead numeric>Now</TableHead>
          <TableHead numeric>Needed</TableHead>
          <TableHead className="w-28">State</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map(({ label, have, needed }) => (
          <TableRow key={label}>
            <TableCell>{label}</TableCell>
            <TableCell numeric>{formatCount(have)}</TableCell>
            <TableCell numeric>{needed == null ? "—" : formatCount(needed)}</TableCell>
            <TableCell>{state(needed == null || have >= needed)}</TableCell>
          </TableRow>
        ))}
        <TableRow>
          <TableCell colSpan={3}>
            {goldOk == null ? "The current version passes the test images, once there are any" : "The current version passes the test images"}
          </TableCell>
          <TableCell>{state(goldOk === true)}</TableCell>
        </TableRow>
      </TableBody>
    </Table>
  );
}

export function FocalCard({
  state,
  status,
  isAdmin,
  busy,
  onFreezeGold,
  onRunBaseline,
  onRequestRetrain,
  onRunBenchmark,
  onPromoteCanary,
  onPromoteActive,
  onOverridePromote,
  onDismissCandidate,
}: {
  state: TrainingPhaseState;
  status: TrainingModelStatus;
  /** Only an admin decides which version answers everybody's requests. */
  isAdmin: boolean;
  /** Another action is on its way, so none of these can start. */
  busy: boolean;
  onFreezeGold: () => void;
  onRunBaseline: () => void;
  onRequestRetrain: () => void;
  onRunBenchmark: () => void;
  onPromoteCanary: () => void;
  onPromoteActive: () => void;
  onOverridePromote: () => void;
  onDismissCandidate: () => void;
}) {
  const gold = status.gold;
  const testSet = testSetLabel(status);
  const primary = (words: string, onClick: () => void) => (
    <Button disabled={busy} onClick={onClick}>
      {words}
    </Button>
  );
  const setAside = (
    <Button variant="ghost" disabled={busy} onClick={onDismissCandidate}>
      Set this version aside
    </Button>
  );

  if ((state.phase === "candidate-passed" || state.phase === "candidate-failed") && state.candidate) {
    return (
      <GateBVerdict
        state={state}
        status={status}
        guardrails={(state.candidate.metadata?.guardrails ?? {}) as GateGuardrailsWire}
        testSet={testSet}
        heldOutPending={gold?.held_out_state === "pending_new_survey"}
        isAdmin={isAdmin}
        busy={busy}
        onPromote={onPromoteCanary}
        onDismiss={onDismissCandidate}
        onRerunBenchmark={onRunBenchmark}
      />
    );
  }

  if (state.phase === "gold-ready-to-freeze" && state.freezeFailed) {
    return (
      <Problem
        title="The test images didn’t pass their checks"
        details={(gold?.freeze_failure_reasons ?? []).map(plainText).join("\n")}
        actions={
          <Button variant="outline" disabled={busy} onClick={onFreezeGold}>
            Try again
          </Button>
        }
      >
        Some of them may be too close to the training images. Your draft is kept.
      </Problem>
    );
  }

  let title: string;
  let body: ReactNode;
  let running = false;
  let actions: ReactNode = null;
  let extra: ReactNode = null;

  switch (state.phase) {
    case "gold-freezing":
      title = "Preparing the test images";
      body = "Ultra is making sure none of them were used for training.";
      running = true;
      break;
    case "retrain-running":
      title = "Training a new version";
      body = "You can compare it with the current one when it finishes.";
      running = true;
      extra = <FinetuneProgress finetune={status.running_finetune} />;
      break;
    case "benchmark-running":
      title =
        status.running_benchmark?.version_id === "baseline" ? "Testing the current version" : "Comparing versions";
      body = `${status.running_benchmark?.version_id === "baseline" ? "It is" : "Both are"} measured on ${testSet}.`;
      running = true;
      break;
    case "gold-ready-to-freeze":
      title = "The test images are ready to prepare";
      body = "They become a fixed set that every new version is measured on before it can replace the current one.";
      if (state.primary === "freeze-gold") actions = primary("Prepare test images", onFreezeGold);
      break;
    case "gold-frozen-no-baseline":
      title = "Test the current version";
      body = "Its score on the test images is the one a new version has to match.";
      if (state.primary === "run-baseline") actions = primary("Test current version", onRunBaseline);
      break;
    case "candidate-unbenchmarked":
      title = "A new version is ready";
      body = "Compare it with the current one on the same test images.";
      actions = (
        <>
          {setAside}
          {state.primary === "run-benchmark" ? primary("Compare versions", onRunBenchmark) : null}
        </>
      );
      break;
    case "canary-soaking": {
      const canary = status.canary;
      const guardrails = (state.canary?.metadata?.guardrails ?? null) as GateGuardrailsWire | null;
      const trialDone = state.primary === "promote-active";
      const compareAgain = state.primary === "run-benchmark";
      title = state.servesBuiltInOnly ? "The live trial is waiting" : "Live trial in progress";
      body = state.servesBuiltInOnly ? (
        "New versions aren’t used on this server yet. Detection still runs on the model Ultra came with."
      ) : (
        <>
          <p>
            {canary
              ? `The new version answers ${Math.round((canary.traffic_fraction ?? 0.1) * 100)}% of live requests. `
              : "The new version answers a small share of live requests. "}
            The current one answers the rest.
          </p>
          {canary?.drift_note ? <p>{canary.drift_note}</p> : null}
          {compareAgain ? <p>The comparison it passed is out of date. Compare it with the current one again.</p> : null}
          {trialDone && !isAdmin ? <p>An admin can now switch everyone to it.</p> : null}
        </>
      );
      running = !state.servesBuiltInOnly;
      if (trialDone && isAdmin) actions = primary("Use it for everyone", onPromoteActive);
      if (compareAgain) actions = primary("Compare versions", onRunBenchmark);
      extra = (
        <>
          {canary ? (
            <Progress
              className="max-w-(--frame-reading)"
              label="Trial runs"
              detail={
                canary.runs_observed < canary.min_soak_runs
                  ? `${formatCount(canary.runs_observed)} of ${formatCount(canary.min_soak_runs)}`
                  : `${formatCount(canary.runs_observed)}, ${formatCount(canary.min_soak_runs)} needed`
              }
              value={canary.runs_observed}
              max={canary.min_soak_runs}
            />
          ) : null}
          {trialDone || state.requiresOverride ? (
            <TorchCaveat version={state.canary} status={status} />
          ) : null}
          {state.requiresOverride ? (
            <>
              <Caveat title="Not checked on a new survey">
                {`There are no labeled images yet from a survey this model hasn’t seen. ${
                  isAdmin
                    ? "You can still switch everyone to it, and your reason is recorded."
                    : "An admin can still switch everyone to it, and gives a reason that is recorded."
                }`}
              </Caveat>
              {isAdmin ? (
                <div>
                  <Button variant="outline" disabled={busy} onClick={onOverridePromote}>
                    Switch everyone anyway
                  </Button>
                </div>
              ) : null}
            </>
          ) : null}
          {guardrails?.benchmarked_at ? <Provenance guardrails={guardrails} testSet={testSet} /> : null}
        </>
      );
      break;
    }
    case "gold-blocked":
      if (gold?.qualifying_prior_frames == null) {
        title = "A test survey is needed";
        body = "Connect a survey the model hasn’t learned from, so versions can be compared on it.";
      } else {
        title = `${formatCount(gold.qualifying_prior_frames)} test images so far`;
        body = "There aren’t enough yet to compare versions.";
      }
      break;
    default: {
      const constraint = deriveBindingConstraint(status);
      if (state.phaseClass !== "rest") {
        title = "Ready to train a new version";
        body = "There are enough new images. You can compare the result before an admin decides whether to switch.";
        if (state.primary === "request-retrain") actions = primary("Train a new version", onRequestRetrain);
      } else if (state.goldUnknown) {
        title = "No test images yet";
        body = "Versions can be compared once there is a fixed set of images to measure them on.";
      } else if (state.benchmarkOnly) {
        title = "This model isn’t trained here";
        body = "You can still follow its data and compare its versions.";
      } else {
        title = "Nothing needs you now";
        body = constraint
          ? `${formatCount(constraint.have)} of ${formatCount(constraint.needed)} ${constraint.label} before the next update.`
          : null;
      }
      if (status.last_benchmark_at)
        extra = (
          <p className="text-caption text-muted-foreground">Last compared {formatTimestamp(status.last_benchmark_at)}</p>
        );
    }
  }

  const showsNeeds = state.phaseClass === "rest" || (state.phase === "idle" && state.gateReady);
  return (
    <div className="grid gap-4" data-phase={state.phase}>
      <Step title={title} running={running} actions={actions}>
        {typeof body === "string" ? <p>{body}</p> : body}
      </Step>
      {extra}
      {showsNeeds ? (
        <Fold title="What training needs">
          <TrainingNeeds status={status} goldOk={state.goldUnknown ? null : status.canonical_benchmark_ready} />
        </Fold>
      ) : null}
    </div>
  );
}
