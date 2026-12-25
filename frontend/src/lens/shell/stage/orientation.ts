/** How the axes of the data lie while a volume turns. */
import type { Vec2, Vec3, VolumeCamera } from "../../engine/protocol";
import { AXES, type LensFile } from "../../model/source";

export interface AxisSeen {
  letter: string;
  /** Where its end is seen from its start, right and down. An axis across the line of sight has
   * the length 1. */
  end: Vec2;
  /** From −1, straight towards the eye, to 1, straight away from it. */
  depth: number;
}

/** The directions that lie right, down and away on the screen. */
const screenOf = ([x, y, z, w]: VolumeCamera["orientation"]): [Vec3, Vec3, Vec3] => [
  [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
  [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
  [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
];

/** The axes that have a name: right, anterior and superior in a patient, else those along which
 * the samples lie. */
const namedAxes = ({ isPatient, opened }: LensFile): { letter: string; direction: Vec3 }[] =>
  AXES.map((axis) => {
    if (isPatient) {
      const direction = AXES.map((other) => Number(other === axis)) as Vec3;
      return { letter: "RAS"[axis], direction };
    }
    const [x = 0, y = 0, z = 0] = opened.info.space.indexToWorld.slice(axis * 3, axis * 3 + 3);
    const length = Math.hypot(x, y, z) || 1;
    return { letter: "XYZ"[axis], direction: [x / length, y / length, z / length] };
  });

const along = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The three axes as they are seen now, the farthest first. */
export const axesSeen = (file: LensFile, { orientation }: VolumeCamera): AxisSeen[] => {
  const [right, down, away] = screenOf(orientation);
  return namedAxes(file)
    .map(({ letter, direction }): AxisSeen => {
      const end: Vec2 = [along(direction, right), along(direction, down)];
      return { letter, end, depth: along(direction, away) };
    })
    .sort((a, b) => b.depth - a.depth);
};
