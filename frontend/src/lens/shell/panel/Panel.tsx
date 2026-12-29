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
import { Well } from "./Well";
import { useLens } from "../context";
import "./panel.css";

export function Panel({ isWaiting, isStepping = false }: {
  isWaiting: boolean;
  /** Whether it waits for another picture of the same file. */
  isStepping?: boolean;
}) {
  const { plate } = useLens().session.file;
  const canStep = isStepping && plate !== null;
  const groups = (
    <>
      <Position />
      <Volume />
      <Cutaway />
      <Channels />
      <Contrast />
      <More />
      <Measure />
    </>
  );
  return (
    <ViewerPanel aria-label="Controls" className="lens-panel" inert={isWaiting && !canStep}>
      {plate ? <Well plate={plate} /> : <Picture />}
      {plate ? (
        // From well to well one can go on while the next picture is on its way.
        <div className="lens-panel-rest" inert={isWaiting}>
          {groups}
        </div>
      ) : (
        groups
      )}
    </ViewerPanel>
  );
}
