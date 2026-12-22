import { describePhaseMetadata } from "./formatters";

type PhaseMetadataSummaryProps = {
  phaseNames: string[];
  source?: string | null;
  provenance?: string | null;
};

export function PhaseMetadataSummary({
  phaseNames,
  source,
  provenance,
}: PhaseMetadataSummaryProps) {
  if (phaseNames.length === 0) {
    return null;
  }
  const description = describePhaseMetadata(source, provenance);
  return (
    <div className="grid gap-1" data-hdf5-material-phases="true">
      <p className="text-muted-foreground">{description.label}</p>
      <p>{phaseNames.join(" • ")}</p>
      {description.detail ? <p className="text-caption text-muted-foreground">{description.detail}</p> : null}
    </div>
  );
}
