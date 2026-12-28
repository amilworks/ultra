import { deriveTorchMismatch } from "@/features/training/state";
import type { TrainingModelStatus, TrainingModelVersionRecord } from "@/types";
import { Caveat } from "./Step";

/** Stands where a version is promoted, when its scores come from another PyTorch than live requests run on. */
export function TorchCaveat({
  version,
  status,
}: {
  version: TrainingModelVersionRecord | null;
  status: TrainingModelStatus;
}) {
  const mismatch = deriveTorchMismatch(version, status);
  if (!mismatch) return null;
  return (
    <Caveat title="Measured on another PyTorch version">
      {`The comparison ran on PyTorch ${mismatch.measured}, and live requests run on ${mismatch.serving}. A few results can differ from the ones measured here.`}
    </Caveat>
  );
}
