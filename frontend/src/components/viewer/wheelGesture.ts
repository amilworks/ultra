// The wheel on a picture: the deep-zoom canvas, the direct-plane canvas and the figure
// lightbox share it, so they behave identically. Lens keeps drag
// as the primary pan gesture; vertical wheel / trackpad scroll zooms so a fitted
// image does not feel inert on Mac trackpads. Horizontal-dominant trackpad scroll
// still pans for users who intentionally side-scroll across a zoomed image.
export type WheelLike = {
  deltaX: number;
  deltaY: number;
  deltaMode: number;
  ctrlKey: boolean;
  metaKey: boolean;
};

export const classifyWheelGesture = (event: WheelLike): "zoom" | "pan" => {
  if (event.ctrlKey || event.metaKey) {
    return "zoom"; // pinch (macOS fires ctrlKey) or ⌘/ctrl-scroll
  }
  if (event.deltaMode !== 0) {
    return "zoom"; // line/page deltas come from a classic mouse wheel
  }
  if (Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
    return "pan"; // horizontal-dominant trackpad scroll
  }
  return "zoom";
};

const WHEEL_LINE_HEIGHT_PX = 16;
const WHEEL_ZOOM_DELTA_LIMIT = 240;
const WHEEL_ZOOM_SENSITIVITY = 0.00115;
const PINCH_ZOOM_SENSITIVITY = 0.0027;

/** How much one wheel event zooms: a notch of a mouse, or a small part of a pinch. */
export function wheelDeltaToZoomFactor(deltaY: number, deltaMode: number, ctrlKey: boolean, viewportHeight: number) {
  if (!Number.isFinite(deltaY) || deltaY === 0) {
    return 1;
  }
  const normalizedDelta =
    deltaMode === 1
      ? deltaY * WHEEL_LINE_HEIGHT_PX
      : deltaMode === 2
        ? deltaY * Math.max(1, viewportHeight)
        : deltaY;
  const boundedDelta = Math.min(WHEEL_ZOOM_DELTA_LIMIT, Math.max(-WHEEL_ZOOM_DELTA_LIMIT, normalizedDelta));
  const sensitivity = ctrlKey ? PINCH_ZOOM_SENSITIVITY : WHEEL_ZOOM_SENSITIVITY;
  return Math.exp(-boundedDelta * sensitivity);
}
