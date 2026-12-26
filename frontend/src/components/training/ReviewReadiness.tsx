import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import { Stat, Stats } from "@/components/ui/stats";
import type { TrainingModelStatus } from "@/types";
import { FinetuneProgress } from "./FocalCard";
import { formatCount, plainText } from "./format";
import { Step } from "./Step";

type Props = {
  status: TrainingModelStatus;
  busy: boolean;
  reviewing: boolean;
  /** A training run is on its way, whichever job is doing it. */
  retraining?: boolean;
  releaseInProgress: boolean;
  onReview?: () => void;
  onCheck: () => void;
  onFreeze: () => void;
  onBaseline: () => void;
  onTrain: () => void;
};

export function ReviewReadiness({
  status,
  busy,
  reviewing,
  retraining = false,
  releaseInProgress,
  onReview,
  onCheck,
  onFreeze,
  onBaseline,
  onTrain,
}: Props) {
  const counts = status.retrain_gate_counts as Record<string, unknown>;
  const thresholds = status.retrain_gate_thresholds ?? {};
  const minClass = thresholds.min_per_class_objects as Record<string, number> | undefined;
  const added = status.per_class_new_objects;
  const job = status.review_job;
  const jobRunning = !!job && ["queued", "running"].includes(job.status);
  const checking = reviewing || (jobRunning && job.job_type === "training.sync");
  const failed = job && ["failed", "canceled"].includes(job.status);
  const rows = [
    ["Images", Number(counts.reviewed_images), Number(thresholds.min_reviewed)],
    ["Total labels", Number(counts.total_objects), Number(thresholds.min_new_objects)],
    ["Prairie dogs", added?.prairie_dog, minClass?.prairie_dog],
    ["Burrows", added?.burrow, minClass?.burrow],
  ] as const;
  const enough = rows.every(([, n, min]) => n != null && min != null && n >= min);
  const frozen = status.gold?.freeze_state === "frozen";
  const waiting = status.gold?.freeze_state === "freezing" || !!status.running_benchmark;
  const needsCheck = status.reviewed_images > 0 && !counts.synced;
  const inFlight = checking || jobRunning || retraining || waiting;
  let title = "Keep reviewing images";
  let text = "Finish more images to give RareSpot examples of both prairie dogs and burrows.";
  let action: (() => void) | undefined = onReview;
  let label = status.reviewed_images + status.unreviewed_images === 0 ? "Add images" : "Continue reviewing";
  if (inFlight) {
    title = checking
      ? "Checking your reviews"
      : jobRunning || retraining
        ? "Training a new version"
        : status.running_benchmark
          ? "Testing the current version"
          : "Preparing the test images";
    text = "You can keep reviewing. The current version stays in use.";
    action = undefined;
  } else if (needsCheck) {
    title = "Check your completed images";
    text =
      "Ultra checks the labels and looks for related images that need to stay together. This doesn’t start training.";
    label = "Check reviews";
    action = onCheck;
  } else if (counts.synced && Number(counts.independent_groups) < 2) {
    title = "Add a different survey";
    text =
      "Labeled images from at least two separate flights let Ultra check the model on images it hasn’t learned from.";
  } else if (status.retrain_gate) {
    title = "Ready to train a new version";
    text =
      "RareSpot learns from a copy of your checked images. You can compare the results before an admin decides whether to switch.";
    action = onTrain;
    label = "Train a new version";
  } else if (enough) {
    action = undefined;
    if (!frozen) {
      title = "Set aside independent test images";
      text = "A separate, labeled survey lets you compare both versions fairly.";
      if (counts.gold_source_configured) {
        action = onFreeze;
        label = status.gold?.freeze_state === "failed" ? "Try again" : "Prepare test images";
      }
    } else if (!counts.baseline_passed) {
      title = "Test the current version";
      text = "It has to pass the same checks as a new version before training can start.";
      action = onBaseline;
      label = "Test current version";
    } else if (Number(counts.days_remaining) > 0) {
      const hours = Math.ceil(Number(counts.days_remaining) * 24);
      title = "Waiting for the next update";
      text = `Training can run again in about ${formatCount(hours)} ${hours === 1 ? "hour" : "hours"}.`;
    } else {
      title = "Training isn’t available yet";
      text = "Your checked images are saved.";
    }
  }
  const freezeFailures = releaseInProgress ? [] : (status.gold?.freeze_failure_reasons ?? []);
  const missing = [
    !frozen && !counts.gold_source_configured && "an independent test survey",
    !counts.compute_configured && "a training GPU",
  ].filter(Boolean);
  return (
    <section className="grid gap-6" aria-label="Model update">
      {/* While a new version waits for a decision, that decision is the next step. */}
      {releaseInProgress ? null : (
        <div className="grid gap-4">
          <Step
            title={title}
            running={inFlight}
            actions={
              action && (
                <Button disabled={busy} onClick={action}>
                  {label}
                </Button>
              )
            }
          >
            <p>{text}</p>
          </Step>
          {inFlight && !checking ? <FinetuneProgress finetune={status.running_finetune} /> : null}
        </div>
      )}
      {freezeFailures.length ? (
        <Problem
          title="The test images didn’t pass their checks"
          details={freezeFailures.map(plainText).join("\n")}
        >
          Some of them may be too close to the training images.
        </Problem>
      ) : null}
      {failed && !checking ? (
        <Problem
          title={
            job.job_type === "training.sync" ? "Ultra couldn’t check your reviews" : "Ultra couldn’t finish training"
          }
          details={job.error}
        >
          {job.job_type === "training.sync"
            ? "Your reviews are safe. Check them again when you’re ready."
            : "Your current version is unchanged."}
        </Problem>
      ) : null}
      <div className="grid gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-x-6">
          <h2 className="text-heading text-foreground">
            {status.last_retrain_at ? "New since the last update" : "Progress toward the first update"}
          </h2>
          <p className="text-small text-muted-foreground tabular-nums">
            {status.reviewed_images} complete · {status.unreviewed_images} unfinished
          </p>
        </div>
        <Stats className="@max-2xl:grid-cols-2">
          {rows.map(([name, n, min]) => {
            const have = Number.isFinite(n) ? Number(n) : null;
            return (
              <Stat
                key={name}
                label={name}
                value={
                  <>
                    {have == null ? "—" : formatCount(have)}{" "}
                    {min ? (
                      <span className="text-body text-muted-foreground">
                        {have != null && have >= min ? `${formatCount(min)} needed` : `of ${formatCount(min)}`}
                      </span>
                    ) : null}
                  </>
                }
              >
                {min ? (
                  <Progress
                    yours
                    className="mt-2 gap-0"
                    label={<span className="sr-only">{name}</span>}
                    value={Math.min(have ?? 0, min)}
                    max={min}
                  />
                ) : null}
              </Stat>
            );
          })}
        </Stats>
        {counts.synced === true && (
          <p className="text-caption text-muted-foreground">
            Reviews checked · {String(counts.independent_groups)} independent{" "}
            {counts.independent_groups === 1 ? "group" : "groups"} with labels
          </p>
        )}
      </div>
      {missing.length > 0 && (
        <Notice title="Training can’t start yet.">
          A workspace administrator needs to connect {missing.join(" and ")}. You can still review and check images.
        </Notice>
      )}
    </section>
  );
}
