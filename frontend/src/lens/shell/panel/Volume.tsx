/** How the volume is seen, and from where. */
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import {
  ViewerPanelGroup,
  ViewerPanelRow,
  ViewerPanelSelect,
  ViewerSlider,
} from "@/components/viewer/ViewerPanel";
import type { Viewpoint, VolumeMode } from "../../engine/protocol";
import { THRESHOLDS } from "../../model/contrast";
import { VOLUME } from "../../model/layout";
import { thresholdLine } from "../../model/lines";
import { isAllMasks } from "../../model/mask";
import { plain } from "../../model/numbers";
import { shortValue } from "../../model/reading";
import { viewportOf } from "../../model/overlay";
import { setVolume } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";
import { FactorSlider } from "./FactorSlider";

const VIEWPOINTS: { from: Viewpoint; name: string }[] = [
  { from: "tilted", name: "Tilted" },
  { from: "front", name: "Front" },
  { from: "top", name: "Top" },
  { from: "side", name: "Side" },
];

const MODES: { value: VolumeMode; label: string }[] = [
  { value: "maximum", label: "Maximum" },
  { value: "mean", label: "Average" },
  { value: "composite", label: "Solid" },
  { value: "surface", label: "Surface" },
];

/** Those of a colour picture. The largest red, green and blue on a line of sight lie in different
 * places, so together they are the colour of nothing. A surface has the colour of one channel. */
const COLOR_MODES = MODES.filter(({ value }) => value === "mean" || value === "composite");

const percent = (part: number): string => `${Math.round(part * 100)}%`;

export function Volume() {
  const { session, portal } = useLens();
  const { isLabels, isRgb, opened } = session.file;
  const first = opened.view.volume;
  const { view, mode, light, density, isMask } = useStore(session.state, (state) => ({
    view: state.view,
    mode: state.volume.mode,
    light: state.volume.light,
    density: state.volume.density / first.density,
    isMask: !isLabels && isAllMasks(state),
  }));
  if (view !== "volume") return null;
  // Labels are solid, and a mask is seen from outside. There is nothing to choose.
  const isBody = isLabels || isMask;
  const isSolid = !isBody && mode === "composite";
  const isSurface = !isBody && mode === "surface";
  return (
    <ViewerPanelGroup title="Volume">
      <ViewFrom />
      {isBody ? null : (
        <ViewerPanelSelect
          label="Projection"
          value={mode}
          options={isRgb ? COLOR_MODES : MODES}
          onValueChange={(value) => session.apply(setVolume({ mode: value as VolumeMode }))}
          container={portal}
        />
      )}
      {isSolid ? (
        <>
          <FactorSlider
            label="Density"
            factor={density}
            display={`×${plain(density, 2)}`}
            most={32}
            onFactorChange={(factor) =>
              session.apply(setVolume({ density: first.density * factor }))
            }
          />
          <ThresholdSlider {...THRESHOLDS.composite} />
        </>
      ) : null}
      {isSurface ? <ThresholdSlider {...THRESHOLDS.surface} /> : null}
      {isSolid || isSurface || isBody ? (
        <ViewerSlider
          label="Light"
          value={light}
          display={percent(light)}
          min={0}
          max={1}
          step={0.01}
          onValueChange={(value) => session.apply(setVolume({ light: value }))}
        />
      ) : null}
    </ViewerPanelGroup>
  );
}

function ViewFrom() {
  const { session } = useLens();
  const seenFrom = useStore(
    session.report,
    (report) => viewportOf(report, VOLUME)?.from ?? null,
  );
  return (
    <ViewerPanelRow label="View from">
      <ToggleGroup
        type="single"
        aria-label="View from"
        value={seenFrom ?? ""}
        onValueChange={(from) => {
          if (from) session.gesture(VOLUME, { kind: "look", from: from as Viewpoint });
        }}
      >
        {VIEWPOINTS.map(({ from, name }) => (
          <ToggleGroupItem key={from} value={from}>
            {name}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
    </ViewerPanelRow>
  );
}

function ThresholdSlider({ label, of }: { label: string; of: "floor" | "surface" }) {
  const { session } = useLens();
  const { file } = session;
  const { channel, value, ...line } = useStore(session.state, (state) =>
    thresholdLine(file, state, state.volume[of]),
  );
  return (
    <ViewerSlider
      label={label}
      value={value}
      display={channel === null ? percent(value) : shortValue(file, channel, value)}
      {...line}
      onValueChange={(next) => {
        const threshold = channel === null ? { part: next } : { channel, value: next };
        session.apply(setVolume({ [of]: threshold }));
      }}
    />
  );
}
