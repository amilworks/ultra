// What the training data holds. A class the model can't learn is said in a sentence, not a number.

import { Stat, Stats } from "@/components/ui/stats";
import type { TrainingModelStatus } from "@/types";
import { formatCount, formatTimestamp } from "./format";

export function TrainingStatTiles({ status }: { status: TrainingModelStatus }) {
  const reviewed = Number(status.reviewed_images ?? 0);
  const unreviewed = Number(status.unreviewed_images ?? 0);
  const total = reviewed + unreviewed;
  const newSinceTrain = Object.values(status.per_class_new_objects ?? {}).reduce(
    (sum, value) => sum + Number(value ?? 0),
    0,
  );
  const source = [
    status.dataset_name,
    status.dataset_id,
    status.last_sync_at ? `checked ${formatTimestamp(status.last_sync_at)}` : null,
  ].filter(Boolean);

  return (
    <>
      <Stats className="@max-2xl:grid-cols-2">
        <Stat label="Reviewed images" value={formatCount(reviewed)}>
          {total > 0 ? `${Math.round((reviewed / total) * 100)}% of all images` : null}
        </Stat>
        <Stat label="Not reviewed" value={formatCount(unreviewed)} />
        {Object.entries(status.class_counts ?? {}).map(([name, value]) => (
          <Stat
            key={name}
            label={`${name.charAt(0).toUpperCase()}${name.slice(1).replace(/_/g, " ")} labels`}
            value={formatCount(Number(value ?? 0))}
          />
        ))}
        <Stat
          label="New since the last update"
          value={formatCount(newSinceTrain)}
          // Two to a row where it is narrow, so an odd one out takes the row.
          className="@max-2xl:last:odd:col-span-2"
        />
      </Stats>
      {source.length ? <p className="text-caption text-muted-foreground">{source.join(" · ")}</p> : null}
      {Object.entries(status.unsupported_class_counts ?? {}).map(([name, raw]) => {
        const record = raw as { count?: number; disposition?: string } | number;
        const count = typeof record === "number" ? record : Number(record?.count ?? 0);
        const disposition = typeof record === "object" ? record?.disposition : undefined;
        if (!count) {
          return null;
        }
        return (
          <p key={name} className="max-w-(--frame-reading) text-body text-ink-secondary">
            {formatCount(count)} {name.replace(/_/g, " ")} labels aren’t used.{" "}
            {disposition === "ignore"
              ? "Those parts of the images are left out of training and don’t count as false alarms."
              : "The model doesn’t learn this class."}
          </p>
        );
      })}
    </>
  );
}
