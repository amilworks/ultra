import { Button } from "@/components/ui/button";
import type { TrainingModelStatus } from "@/types";

type Props = {
  status: TrainingModelStatus;
  busy: boolean;
  reviewing: boolean;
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
  const running = job && ["queued", "running"].includes(job.status);
  const checking = reviewing || (running && job.job_type === "training.sync");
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
  let title = "Keep reviewing images";
  let text = "Finish more images to give RareSpot examples of both prairie dogs and burrows.";
  let action: (() => void) | undefined = onReview;
  let label = status.reviewed_images + status.unreviewed_images === 0 ? "Add images" : "Continue reviewing";
  if (checking || running || waiting) {
    title = checking
      ? "Checking your reviews…"
      : running
        ? "Training a new version…"
        : status.running_benchmark
          ? "Testing the current model…"
          : "Preparing the test images…";
    text = "You can keep reviewing. The current model stays in use.";
    action = undefined;
  } else if (needsCheck && !releaseInProgress) {
    title = "Check your completed images";
    text =
      "We'll check the labels and look for related images that need to stay together. This step won’t start training.";
    label = "Check reviews";
    action = onCheck;
  } else if (releaseInProgress) {
    title = "A new version is being reviewed";
    text = "Compare its results below before starting another update.";
    action = undefined;
  } else if (counts.synced && Number(counts.independent_groups) < 2) {
    title = "Add a different survey";
    text =
      "We need labeled images from at least two separate flights so we can check the model on images it hasn’t learned from.";
  } else if (status.retrain_gate) {
    title = "Ready to train a new version";
    text =
      "RareSpot will learn from a copy of your checked images. You’ll compare the results before deciding whether to switch.";
    action = onTrain;
    label = "Train a new version";
  } else if (enough) {
    action = undefined;
    if (!frozen) {
      title = "Set aside independent test images";
      text = "A separate, labeled survey lets us compare both versions fairly.";
      if (counts.gold_source_configured) {
        action = onFreeze;
        label = status.gold?.freeze_state === "failed" ? "Retry test setup" : "Prepare test images";
      }
    } else if (!counts.baseline_passed) {
      title = "Test the current version";
      text = "It needs to pass the same checks as a new version before training can start.";
      action = onBaseline;
      label = "Test current version";
    } else if (Number(counts.days_remaining) > 0) {
      title = "Waiting for the next update";
      text = "Training can run again in about " + Math.ceil(Number(counts.days_remaining) * 24) + " hours.";
    } else {
      title = "Training isn’t available yet";
      text = "Your checked images are saved.";
    }
  }
  return (
    <section className="review-readiness" aria-label="Model update">
      <div className="review-update-lead">
        <div aria-live="polite">
          <h2>{title}</h2>
          <p>{text}</p>
        </div>
        {action && (
          <Button disabled={busy} onClick={action}>
            {label}
          </Button>
        )}
      </div>
      {status.gold?.freeze_failure_reasons?.map((reason) => (
        <p key={reason} role="alert">
          {reason}
        </p>
      ))}
      {failed && !checking && (
        <p role="alert">
          {job.job_type === "training.sync"
            ? "The last check didn’t finish."
            : "The update didn’t finish. Your current version is unchanged."}{" "}
          {job.error}
        </p>
      )}
      <div className="review-milestones">
        <h3>
          {status.last_retrain_at ? "New since the last training run" : "Progress toward the first update"}
        </h3>
        <p>
          {status.reviewed_images} complete · {status.unreviewed_images} unfinished
        </p>
        <div className="review-metrics">
          {rows.map(([name, n, min]) => (
            <div key={name}>
              <span>{name}</span>
              <strong>
                {Number.isFinite(n) ? n : "—"} <small>of {min || "—"}</small>
              </strong>
              {min != null && min > 0 && <progress max={min} value={Math.min(n ?? 0, min)} aria-label={name} />}
            </div>
          ))}
        </div>
        {counts.synced === true && (
          <p>
            Reviews checked · {String(counts.independent_groups)} independent{" "}
            {counts.independent_groups === 1 ? "group" : "groups"} with labels
          </p>
        )}
      </div>
      {((!frozen && !counts.gold_source_configured) || !counts.compute_configured) && (
        <div className="review-setup">
          <h3>Before training can start</h3>
          <p>
            A workspace administrator needs to connect{" "}
            {[
              !frozen && !counts.gold_source_configured && "an independent test survey",
              !counts.compute_configured && "a training GPU",
            ]
              .filter(Boolean)
              .join(" and ")}
            . You can still review and check images.
          </p>
        </div>
      )}
    </section>
  );
}
