/** The quiet lines under the names of closed groups of the panel. */
import type { Projection } from "../engine/protocol";
import { hasMask } from "./mask";
import { isThick, thicknessText } from "./position";
import type { LensFile } from "./source";
import type { LensState } from "./state";
import type { Convention } from "./view";

export const PROJECTIONS: Record<Projection, string> = {
  maximum: "Maximum",
  mean: "Average",
  minimum: "Minimum",
};

/** Which side of a patient is on the left of the screen. */
const SIDES: Record<Convention, string> = {
  neurological: "Patient’s left on the left",
  radiological: "Patient’s left on the right",
  "as-stored": "As stored",
};

const joined = (parts: (string | false)[]): string | null =>
  parts.filter(Boolean).join(" · ") || null;

/** What is left in each direction in which the volume is cut: `Axial 1–90`. */
export const cutSummary = ({ directions, size }: LensFile, { volume }: LensState): string | null =>
  joined(
    directions.map(({ axis, slider }) => {
      const [first, last] = volume.cut[axis];
      const isWhole = first === 0 && last === size[axis] - 1;
      return !isWhole && `${slider} ${first + 1}–${last + 1}`;
    }),
  );

/** What is not as usual under "More", and for patients which side is left. */
export const moreSummary = (
  file: LensFile,
  state: LensState,
  { convention, isPerspective, savesData }: {
    convention: Convention;
    isPerspective: boolean;
    /** Whether slices are coarser than they could be, or would be without "Full detail". */
    savesData: boolean;
  },
): string | null => {
  const { isLabels, isRgb, isPatient } = file;
  const { view, isSmooth, hasCrosshair, mixing, shown, projection, volume } = state;
  const overlap = !isRgb && shown.length > 1 && mixing === "maximum" && "Brightest";
  const detail = volume.isFullDetail && "Full detail";
  if (view === "volume") return joined([overlap, isPerspective && "Perspective", detail]);
  const length = thicknessText(file, state);
  return joined([
    !isLabels && !hasMask(state) && isSmooth !== isPatient && (isSmooth ? "Smooth" : "Not smooth"),
    view === "slices" && !hasCrosshair && "No crosshair",
    overlap,
    isPatient && SIDES[convention],
    view === "slices" && savesData && detail,
    !isLabels && isThick(file, state) && (isRgb ? length : `${length}, ${PROJECTIONS[projection]}`),
  ]);
};
