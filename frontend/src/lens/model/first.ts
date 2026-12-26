/** The first look at a file, before anybody has touched anything. */
import { CHANNEL_COLORS, solidOf } from "./colors";
import { commonWindow } from "./contrast";
import { AXES, type Axis, type LensFile } from "./source";
import { wholeCut, type ChannelLook, type LensState } from "./state";

/** Slices this much farther apart than samples along the other axes were taken in that
 * direction. */
const THICKER = 1.2;

/** The slices that a file is first seen in. */
const firstDirection = ({ spacing, flat, isPatient, directions }: LensFile): Axis => {
  if (flat !== null) return flat;
  if (!isPatient) return 2;
  const thickest = AXES.find((axis) =>
    AXES.every((other) => other === axis || spacing[axis] >= THICKER * spacing[other]),
  );
  return thickest ?? directions[0].axis;
};

export const firstState = (file: LensFile): LensState => {
  const { view, channels, info } = file.opened;
  const { mode, density, floor, surface, lighting } = view.volume;
  const visible = view.channels.map(({ channel }) => channel).sort((a, b) => a - b);
  // Of labels one channel is shown at a time.
  const shown = file.isLabels ? visible.slice(0, 1) : visible;
  const ofColors = file.isRgb ? commonWindow(view.channels.map(({ window }) => window)) : null;
  const looks = channels.map(
    ({ window, gamma = 1, invert = false, color }): ChannelLook => ({
      window: file.isRgb ? ofColors : window,
      isProvisional: false,
      isChosen: false,
      gamma,
      invert,
      color,
      isMask: false,
      threshold: null,
    }),
  );
  return {
    view: "2d",
    showsMetadata: false,
    across: firstDirection(file),
    time: info.initialTime,
    point: info.initialIndex,
    isPointSet: false,
    channels: looks,
    shown,
    tried: shown,
    active: shown[0],
    mixing: "add",
    isSmooth: file.isPatient && !file.isLabels,
    thickness: 0,
    projection: "maximum",
    hasCrosshair: true,
    hasMarks: false,
    volume: {
      mode,
      density,
      floor: { part: floor },
      surface: { part: surface },
      light: lighting,
      cut: wholeCut(file),
      isFullDetail: false,
    },
    isMeasuring: false,
    speed: null,
    line: null,
    saved: [],
  };
};

/** The colour that a channel has in the file, also by its name, or as red, green or blue of a
 * picture. Other channels have one of those on offer, which is no more theirs than any other. */
export const colorInFile = ({ opened }: LensFile, channel: number): string | null => {
  const { color } = opened.info.channels[channel];
  const first = solidOf(opened.channels[channel].color);
  return color ?? (CHANNEL_COLORS.some((one) => one.color === first) ? null : first);
};
