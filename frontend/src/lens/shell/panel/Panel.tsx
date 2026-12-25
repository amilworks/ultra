/** The controls for the data: one group for each question, always in this order. A group that has
 * nothing to act on is not there. */
import { ViewerPanel } from "@/components/viewer/ViewerPanel";
import { Channels } from "./Channels";
import { Contrast } from "./Contrast";
import { Cutaway } from "./Cutaway";
import { Measure } from "./Measure";
import { More } from "./More";
import { Picture } from "./Picture";
import { Position } from "./Position";
import { Volume } from "./Volume";
import "./panel.css";

export function Panel({ isWaiting }: { isWaiting: boolean }) {
  return (
    <ViewerPanel aria-label="Controls" className="lens-panel" inert={isWaiting}>
      <Picture />
      <Position />
      <Volume />
      <Cutaway />
      <Channels />
      <Contrast />
      <More />
      <Measure />
    </ViewerPanel>
  );
}
