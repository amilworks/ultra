/** Between places in the data and places on the stage, and what the pointer is on. */
import type { PlaneReport, Report, Vec2, Vec3, ViewportReport } from "../engine/protocol";
import type { Tile } from "./layout";
import { AXES, sampleAt, type LensFile } from "./source";

type Frame = PlaneReport["frame"];

export const viewportOf = (report: Report | null, id: number): ViewportReport | undefined =>
  report?.viewports.find((viewport) => viewport.id === id);

/** The centre of the pixel of the screen that is under a point of the stage. What is there is what
 * the whole pixel shows. A mouse is at the corner of a pixel, and where the page is zoomed it seems
 * to be a tiny bit before it. */
export const centerOfPixel = (point: Vec2, pixelRatio: number): Vec2 =>
  point.map((at) => (Math.floor(at * pixelRatio + 0.001) + 0.5) / pixelRatio) as Vec2;

/** The place in the data at a point of the stage. */
export const placeAt = ({ origin, du, dv }: Frame, [x, y]: Vec2): Vec3 =>
  AXES.map((axis) => origin[axis] + x * du[axis] + y * dv[axis]) as Vec3;

/** The point of the stage at which a place in the data is seen. */
export const pixelOf = ({ origin, du, dv }: Frame, place: Vec3): Vec2 => {
  const along = (step: Vec3) => {
    const length = AXES.reduce<number>((sum, axis) => sum + step[axis] ** 2, 0);
    return (
      AXES.reduce<number>((sum, axis) => sum + (place[axis] - origin[axis]) * step[axis], 0) /
      length
    );
  };
  return [along(du), along(dv)];
};

/** Whether a place is part of the data. */
export const isInside = ({ size }: LensFile, place: Vec3): boolean =>
  AXES.every((axis) => {
    const sample = sampleAt(place[axis]);
    return sample >= 0 && sample < size[axis];
  });

export const isOnTile = ({ x, y, width, height }: Tile, [px, py]: Vec2): boolean =>
  px >= x && py >= y && px <= x + width && py <= y + height;

/** The middle of the crosshair and a marked point can be taken hold of within this distance,
 * in CSS pixels. */
export const REACH = { mouse: 12, touch: 22 };

export const isNear = ([ax, ay]: Vec2, [bx, by]: Vec2, reach: number): boolean =>
  Math.hypot(ax - bx, ay - by) <= reach;
