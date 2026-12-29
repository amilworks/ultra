/** Marks in the slices what is outside of the window. */
import { ViewerPanelSwitch } from "@/components/viewer/ViewerPanel";
import { MARK_COLORS } from "../../model/colors";
import { hasNoWidth } from "../../model/contrast";
import { setDrawing, type LensState } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";
import { Swatch } from "./Swatch";

/** In a volume a pixel stands for a whole line of samples. Nothing is outside of a threshold. */
const canMark = ({ view, channels, active }: LensState): boolean =>
  view !== "volume" && !channels[active].isMask && !hasNoWidth(channels[active].window);

export function Marks() {
  const { session } = useLens();
  const isThere = useStore(session.state, canMark);
  const isOn = useStore(session.state, ({ hasMarks }) => hasMarks);
  const colors = useMarkColors();
  if (!isThere) return null;
  return (
    <ViewerPanelSwitch
      label="Mark values outside"
      hint={colors}
      checked={isOn}
      onCheckedChange={(hasMarks) => session.apply(setDrawing({ hasMarks }))}
    />
  );
}

/** What the colours of the marks mean, as long as there may be any. */
export const useMarkColors = () => {
  const { session } = useLens();
  const areMarked = useStore(session.state, (state) => state.hasMarks && canMark(state));
  if (!areMarked) return null;
  return (
    <span className="inline-flex flex-wrap gap-x-3">
      <span className="inline-flex items-center gap-1.5">
        <Swatch color={MARK_COLORS.below} /> Blue is too low,
      </span>{" "}
      <span className="inline-flex items-center gap-1.5">
        <Swatch color={MARK_COLORS.above} /> pink is too high
      </span>
    </span>
  );
};
