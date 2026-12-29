/** The samples that a picture on the stage shows, to ask for a window that fits them. */
import type { InSight, Look, Report, Vec2, Vec3 } from "../engine/protocol";
import type { Tile } from "./layout";
import { placeAt, viewportOf } from "./overlay";
import { AXES, EDGE, sampleAt, type LensFile } from "./source";
import type { VolumeLook } from "./state";

/** `null` if there is no picture yet, or none of the data is on it. In the volume it is what the
 * cutaway has left. */
export const inSight = (
  { size }: LensFile,
  { cut }: VolumeLook,
  report: Report | null,
  tile: Tile,
): InSight | null => {
  const viewport = viewportOf(report, tile.id);
  if (!report || !viewport) return null;
  const { plane, detail } = viewport;
  let ends = cut.map(([first, last]): Vec2 => [first, last + 1]);
  if (plane) {
    const [right, bottom] = [tile.x + tile.width, tile.y + tile.height];
    const corners: Vec2[] = [
      [tile.x, tile.y],
      [right, tile.y],
      [tile.x, bottom],
      [right, bottom],
    ];
    const places = corners.map((corner) => placeAt(plane.frame, corner));
    const [first, count] = plane.slices;
    ends = AXES.map((axis): Vec2 => {
      if (axis === tile.id) return [first, first + count];
      const along = places.map((place) => place[axis]);
      const behind = Math.ceil(Math.max(...along) + 0.5 - EDGE);
      return [Math.max(sampleAt(Math.min(...along)), 0), Math.min(behind, size[axis])];
    });
  }
  if (ends.some(([from, to]) => from >= to)) return null;
  const [from, to] = [0, 1].map((end) => ends.map((range) => range[end]) as Vec3);
  return { time: report.shown.time, level: detail.level, from, to };
};

/** Whether the server has yet to compute the coarser levels. That takes it long, and a slice across
 * z is there before, from the file as it is. */
export const waitsForLevels = ({ opened }: LensFile): boolean =>
  opened.info.levels.some(({ computed }) => computed);

/** The slices that are there before those levels. The server may cut some across x and y from the
 * file as well. */
export const slicesBeforeLevels = (file: LensFile): Look[] => {
  if (!waitsForLevels(file)) return [];
  const [{ across }] = file.opened.info.levels;
  const isThere = { z: true, y: across[1] !== null, x: across[0] !== null };
  return (["z", "y", "x"] as const).filter((look) => isThere[look]);
};

/** The slice across z that a file opens with, as it is in the file. */
export const firstSlice = ({ opened, size: [width, height] }: LensFile): InSight => {
  const { initialTime: time, initialIndex } = opened.info;
  const [, , z] = initialIndex;
  return { time, level: 0, from: [0, 0, z], to: [width, height, z + 1] };
};
