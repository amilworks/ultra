/** Measures a distance in a slice. */
import { ViewerPanelSwitch } from "@/components/viewer/ViewerPanel";
import { setMeasuring } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";

export function Measure() {
  const { session } = useLens();
  const { view, isMeasuring } = useStore(session.state, ({ view, isMeasuring }) => ({
    view,
    isMeasuring,
  }));
  if (view === "volume") return null;
  return (
    <ViewerPanelSwitch
      label="Measure"
      checked={isMeasuring}
      onCheckedChange={(isOn) => session.apply(setMeasuring(isOn))}
    />
  );
}
