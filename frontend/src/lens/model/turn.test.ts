import { describe, expect, it } from "vitest";
import type { VolumeCamera, Vec3 } from "../engine/protocol";
import { turned } from "./turn";

type Turn = VolumeCamera["orientation"];
const HALF = Math.SQRT1_2;
/** Seen from the front, a little from above, on the head, and from the side. */
const VIEWS: Record<string, Turn> = {
  front: [0, 0, 0, 1],
  above: [Math.sin(0.2), 0, 0, Math.cos(0.2)],
  "on its head": [0, 0, 1, 0],
  "lying on its side": [0, 0, HALF, HALF],
  patient: [HALF, 0, 0, HALF],
};
const cameraAt = (orientation: Turn): VolumeCamera => ({
  kind: "volume",
  orientation,
  center: [1, 2, 3],
  scale: 4,
  fieldOfView: null,
});

/** Where a direction of the volume points to on the screen: right, down, away. */
const onScreen = ({ orientation: [x, y, z, w] }: VolumeCamera, [a, b, c]: Vec3): Vec3 => {
  // The camera's own axes in the volume are the columns of its rotation.
  const right = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)];
  const down = [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)];
  const away = [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)];
  const along = (axis: number[]) => a * axis[0] + b * axis[1] + c * axis[2];
  return [along(right), along(down), along(away)];
};
const close = (one: readonly number[], other: readonly number[]) =>
  one.forEach((part, at) => expect(part).toBeCloseTo(other[at], 10));

describe.each(Object.entries(VIEWS))("a volume seen %s", (_name, orientation) => {
  const camera = cameraAt(orientation);
  const axes: Vec3[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const [upright] = [...axes].sort(
    (one, other) => Math.abs(onScreen(camera, other)[1]) - Math.abs(onScreen(camera, one)[1]),
  );

  it("is after a whole turn where it was", () => {
    axes.forEach((axis) => close(onScreen(turned(camera, 1), axis), onScreen(camera, axis)));
  });

  it("turns around the one of its axes that stands upright", () => {
    for (const part of [0.1, 0.25, 0.6]) {
      close(onScreen(turned(camera, part), upright), onScreen(camera, upright));
    }
  });

  it("turns with its front to the right", () => {
    // What points at the eye.
    const [x, y, z, w] = orientation;
    const front: Vec3 = [-2 * (x * z + w * y), -2 * (y * z - w * x), -(1 - 2 * (x * x + y * y))];
    expect(onScreen(turned(camera, 0.1), front)[0]).toBeGreaterThan(0.4);
  });

  it("keeps its place and its size", () => {
    expect(turned(camera, 0.3)).toMatchObject({ center: [1, 2, 3], scale: 4, fieldOfView: null });
    expect(Math.hypot(...turned(camera, 0.3).orientation)).toBeCloseTo(1, 12);
  });
});
