/** What is seldom changed about how the data is drawn. */
import { useState } from "react";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import {
  ViewerPanelFold,
  ViewerPanelRow,
  ViewerPanelSelect,
  ViewerPanelSwitch,
  ViewerSlider,
} from "@/components/viewer/ViewerPanel";
import type { Projection } from "../../engine/protocol";
import { VOLUME } from "../../model/layout";
import { hasMask } from "../../model/mask";
import { viewportOf } from "../../model/overlay";
import { isThick, thicknessLine, thicknessText } from "../../model/position";
import { setDrawing, setVolume, type LensState } from "../../model/state";
import { moreSummary, PROJECTIONS } from "../../model/summary";
import type { Convention } from "../../model/view";
import { preferences, setPreferences } from "../../preferences";
import { useStore } from "../../store";
import { useLens } from "../context";

const CONVENTIONS: { value: Convention; label: string }[] = [
  { value: "neurological", label: "Neurological" },
  { value: "radiological", label: "Radiological" },
  { value: "as-stored", label: "As stored" },
];

/** In degrees, from the lower to the upper edge of the picture. */
const FIELD_OF_VIEW = 30;

export function More() {
  const { session, portal } = useLens();
  const { file } = session;
  const [isOpen, setOpen] = useState(false);
  const convention = useStore(preferences, (present) => present.convention);
  const isPerspective = useStore(session.report, (report) => {
    const camera = viewportOf(report, VOLUME)?.camera;
    return camera?.kind === "volume" && camera.fieldOfView !== null;
  });
  // Only a phone shows slices coarser to load less.
  const savesData = useStore(
    session.report,
    (report) => report?.viewports.some(({ detail }) => detail.saving !== null) ?? false,
  );
  // No sample has a value between inside and outside of a mask.
  const isMasked = useStore(session.state, hasMask);
  const { view, isSmooth, hasCrosshair, mixing, isFullDetail, isMixed, summary } = useStore(
    session.state,
    (state) => ({
      view: state.view,
      isSmooth: state.isSmooth,
      hasCrosshair: state.hasCrosshair,
      mixing: state.mixing,
      isFullDetail: state.volume.isFullDetail,
      isMixed: state.shown.length > 1,
      summary: moreSummary(file, state, { convention, isPerspective, savesData }),
    }),
  );
  const isVolume = view === "volume";
  const hasSmooth = !isVolume && !file.isLabels && !isMasked;
  const hasOverlap = isMixed && !file.isRgb;
  const hasSides = !isVolume && file.isPatient;
  const hasThickness = !isVolume && file.hasDepth && !file.isLabels;
  const hasDetail = isVolume
    ? file.opened.info.levels.length > 1
    : view === "slices" && savesData;
  // In the other views there always is something: the crosshair, the perspective.
  if (view === "2d" && !hasSmooth && !hasOverlap && !hasSides && !hasThickness) return null;
  return (
    <ViewerPanelFold title="More" summary={summary} open={isOpen} onOpenChange={setOpen}>
      <div className="grid gap-2">
        {hasSmooth ? (
          <ViewerPanelSwitch
            label="Smooth"
            checked={isSmooth}
            onCheckedChange={(isOn) => session.apply(setDrawing({ isSmooth: isOn }))}
          />
        ) : null}
        {view === "slices" ? (
          <ViewerPanelSwitch
            label="Crosshair"
            checked={hasCrosshair}
            onCheckedChange={(isOn) => session.apply(setDrawing({ hasCrosshair: isOn }))}
          />
        ) : null}
        {hasOverlap ? (
          <ViewerPanelRow label="Overlap">
            <ToggleGroup
              type="single"
              aria-label="Overlap"
              value={mixing}
              onValueChange={(value) => {
                if (value) session.apply(setDrawing({ mixing: value as LensState["mixing"] }));
              }}
            >
              <ToggleGroupItem value="add">Add</ToggleGroupItem>
              <ToggleGroupItem value="maximum">Brightest</ToggleGroupItem>
            </ToggleGroup>
          </ViewerPanelRow>
        ) : null}
        {hasSides ? (
          <ViewerPanelSelect
            label="Left and right"
            value={convention}
            options={CONVENTIONS}
            onValueChange={(value) => setPreferences({ convention: value as Convention })}
            container={portal}
          />
        ) : null}
        {isVolume ? (
          <ViewerPanelSwitch
            label="Perspective"
            checked={isPerspective}
            onCheckedChange={(isOn) => {
              const fieldOfView = isOn ? FIELD_OF_VIEW : null;
              session.gesture(VOLUME, { kind: "perspective", fieldOfView });
            }}
          />
        ) : null}
        {hasDetail ? (
          <ViewerPanelSwitch
            label="Full detail"
            checked={isFullDetail}
            onCheckedChange={(isOn) => session.apply(setVolume({ isFullDetail: isOn }))}
          />
        ) : null}
        {hasThickness ? <Thickness /> : null}
      </div>
    </ViewerPanelFold>
  );
}

/** How much of the data a slice shows. The choice below it appears once that is more than one
 * slice, so nothing moves under the hand. */
function Thickness() {
  const { session } = useLens();
  const { file } = session;
  const { thickness, text, step, steps, hasChoice, projection } = useStore(
    session.state,
    (state) => ({
      thickness: state.thickness,
      text: thicknessText(file, state),
      ...thicknessLine(file, state),
      hasChoice: isThick(file, state) && !file.isRgb,
      projection: state.projection,
    }),
  );
  return (
    <>
      <ViewerSlider
        label="Thickness"
        value={Math.max(Math.round(thickness / step), 1)}
        display={text}
        min={1}
        max={steps}
        onValueChange={(slices) =>
          session.apply(setDrawing({ thickness: slices > 1 ? slices * step : 0 }))
        }
      />
      {hasChoice ? (
        <ToggleGroup
          type="single"
          aria-label="Through the thickness"
          className="w-full"
          value={projection}
          onValueChange={(value) => {
            if (value) session.apply(setDrawing({ projection: value as Projection }));
          }}
        >
          {(["maximum", "mean", "minimum"] as const).map((value) => (
            <ToggleGroupItem key={value} value={value} className="flex-1">
              {PROJECTIONS[value]}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      ) : null}
    </>
  );
}
