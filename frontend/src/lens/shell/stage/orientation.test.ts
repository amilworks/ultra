import { expect, it } from "vitest";
import type { Vec3, VolumeCamera } from "../../engine/protocol";
import { CELLS, fileLike, SCAN, type FileLike } from "../../testing";
import { axesSeen } from "./orientation";

/** The axes of a file by their letters, seen by a camera that was turned around a direction. */
const seen = (like: FileLike, around: Vec3 = [1, 0, 0], degrees = 0) => {
  const half = (degrees / 360) * Math.PI;
  const [x, y, z] = around.map((part) => part * Math.sin(half));
  const orientation: VolumeCamera["orientation"] = [x, y, z, Math.cos(half)];
  const camera = { kind: "volume" as const, orientation, center: [0, 0, 0] as Vec3, scale: 1 };
  const axes = axesSeen(fileLike(like), { ...camera, fieldOfView: null });
  return Object.fromEntries(
    axes.map(({ letter, end, depth }) => [
      letter,
      [...end, depth].map((part) => Math.round(part * 1000) / 1000 + 0),
    ]),
  );
};

it("a patient has right, anterior and superior, however the samples lie", () => {
  // Along right, down and away of the screen.
  const axes = { R: [1, 0, 0], A: [0, 1, 0], S: [0, 0, 1] };
  expect(seen(SCAN)).toEqual(axes);
  const askew = [0, -0.5, 0, 0, 0, 0.5, 5, 0, 0, 10, 20, 30];
  expect(seen({ ...SCAN, indexToWorld: askew })).toEqual(axes);
});

it("everything else has the directions in which its samples lie", () => {
  expect(seen(CELLS)).toEqual({ X: [1, 0, 0], Y: [0, 1, 0], Z: [0, 0, 1] });
  const turned = [0, -0.5, 0, 2, 0, 0, 0, 0, -3, 10, 20, 30];
  expect(seen({ ...CELLS, indexToWorld: turned })).toEqual({
    X: [0, -1, 0],
    Y: [1, 0, 0],
    Z: [0, 0, -1],
  });
});

it("they turn with the volume", () => {
  expect(seen(SCAN, [1, 0, 0], 90)).toEqual({ R: [1, 0, 0], A: [0, 0, -1], S: [0, 1, 0] });
  expect(seen(SCAN, [0, 1, 0], 90)).toEqual({ R: [0, 0, 1], A: [0, 1, 0], S: [-1, 0, 0] });
  expect(seen(SCAN, [0, 0, 1], 90)).toEqual({ R: [0, -1, 0], A: [1, 0, 0], S: [0, 0, 1] });
});

it("the farthest comes first, so that a nearer one is drawn over it", () => {
  expect(Object.keys(seen(SCAN))).toEqual(["S", "R", "A"]);
  const [, , nearest] = Object.keys(seen(SCAN, [1, 0, 0], 90));
  expect(nearest).toBe("A");
});
