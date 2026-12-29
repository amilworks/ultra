/** One turn of a volume, for a video. */
import type { VolumeCamera } from "../engine/protocol";

/** The pictures of one turn, and how many of them are seen in a second. */
export const TURN = { pictures: 240, rate: 30 };

/** A camera after a part of a turn, which runs from 0 to 1. The volume turns as if a hand pulled
 * its front to the right, around the one of its axes that stands most upright on the screen. Around
 * the upright line of the screen itself, a tilted volume would stagger. */
export const turned = (camera: VolumeCamera, part: number): VolumeCamera => {
  const [x, y, z, w] = camera.orientation;
  // Where down on the screen lies in the world.
  const down = [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)];
  const upright = down.map(Math.abs);
  const axis = upright.indexOf(Math.max(...upright));
  const half = Math.PI * part * Math.sign(down[axis]);
  const cosine = Math.cos(half);
  const [a, b, c] = [0, 1, 2].map((one) => (one === axis ? Math.sin(half) : 0));
  return {
    ...camera,
    orientation: [
      cosine * x + a * w + b * z - c * y,
      cosine * y - a * z + b * w + c * x,
      cosine * z + a * y - b * x + c * w,
      cosine * w - a * x - b * y - c * z,
    ],
  };
};
