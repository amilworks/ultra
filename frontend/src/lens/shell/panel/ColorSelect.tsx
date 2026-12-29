/** The colours of a file with a single channel. Where there are several, each has its colour in
 * its line. */
import { ViewerPanelSelect } from "@/components/viewer/ViewerPanel";
import type { ChannelView, ColorMapName } from "../../engine/protocol";
import { COLOR_MAPS } from "../../model/colors";
import { colorInFile } from "../../model/first";
import { isWhole } from "../../model/source";
import { setLook } from "../../model/state";
import type { LensController } from "../../session/controller";
import { useStore } from "../../store";
import { useLens } from "../context";

const MAPS = Object.entries(COLOR_MAPS).map(([value, label]) => ({ value, label }));

/** Takes labels for plain numbers again, and shows them in these colours. */
const leaveLabels = (controller: LensController, color: ChannelView["color"]): void => {
  controller.setMeaning("intensity");
  // The next word is about this file, unless somebody has chosen another one.
  const stop = controller.status.subscribe(() => {
    stop();
    const status = controller.status.get();
    if (status.kind === "open") status.session.apply(setLook(0, { color }));
  });
};

export function ColorSelect({ onLeaveLabels }: { onLeaveLabels?: () => void }) {
  const { session, controller, portal } = useLens();
  const { file } = session;
  const { channels } = file.opened.info;
  const color = useStore(session.state, (state) => state.channels[0].color);
  if (channels.length > 1) return null;
  const inFile = colorInFile(file, 0);
  const present = "map" in color ? color.map : "file";
  const choose = (value: string) => {
    if (value === "labels") {
      controller.setMeaning("labels");
      return;
    }
    const next =
      value === "file" && inFile ? { solid: inFile } : { map: value as ColorMapName };
    if (file.isLabels) {
      leaveLabels(controller, next);
      onLeaveLabels?.();
    } else session.apply(setLook(0, { color: next }));
  };
  return (
    <ViewerPanelSelect
      label="Colors"
      value={file.isLabels ? "labels" : present}
      options={[
        ...(inFile ? [{ value: "file", label: "As in the file" }] : []),
        ...MAPS,
        ...(isWhole(file, 0) ? [{ value: "labels", label: "Labels" }] : []),
      ]}
      onValueChange={choose}
      container={portal}
    />
  );
}
