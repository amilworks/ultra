/** One contrast for all files that are open together, so that what is brighter looks brighter. */
import { ViewerPanelSwitch } from "@/components/viewer/ViewerPanel";
import { useStore } from "../../store";
import { useLens } from "../context";

export function SameForAll({ channel }: { channel: number }) {
  const { session, controller, hasOthers } = useLens();
  const { opened, isRgb } = session.file;
  const hasPictures = opened.images.length > 1;
  const isOn = useStore(controller.common, (common) => common.isOn);
  const isAlone = useStore(controller.common, ({ alone }) => alone.includes(channel));
  if (!hasOthers && !hasPictures && !isOn) return null;
  const other = hasPictures && !hasOthers ? "picture" : "file";
  const alone = `No other ${other} so far ${isRgb ? "is like this one" : "has this channel"}`;
  return (
    <ViewerPanelSwitch
      label={`Same for all ${other}s`}
      hint={isAlone ? alone : null}
      checked={isOn}
      onCheckedChange={(isWanted) => controller.setCommon(isWanted)}
    />
  );
}
