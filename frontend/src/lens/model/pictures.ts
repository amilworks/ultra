/** The way from one picture of a store to the next: what the keys N and P open. */
import { beside, fieldBeside, fieldSpoken, wellBeside, wellSpoken } from "./plate";
import type { LensFile } from "./source";

export interface Step {
  step: 1 | -1;
  /** In a plate: to another field of the well, and not to another well. */
  isInWell: boolean;
}

/** `open` is the path of the picture on the stage, and `asked` the one that somebody has asked for
 * last. It may still be on its way. Those in `lost` could not be opened, and are passed. */
export const pictureBeside = (
  { plate, opened }: LensFile,
  { open, asked, lost }: { open: string; asked: string; lost: ReadonlySet<string> },
  { step, isInWell }: Step,
): { path: string; spoken: string } | null => {
  if (plate && isInWell) {
    const path = fieldBeside(plate, open, asked, step, lost);
    return path === null ? null : { path, spoken: fieldSpoken(plate, open, path) };
  }
  if (plate) {
    const path = wellBeside(plate, asked, step, lost);
    return path === null ? null : { path, spoken: wellSpoken(path) };
  }
  const { images } = opened;
  if (isInWell || images.length < 2) return null;
  const path = beside(images.map((image) => image.path), asked, step, lost);
  const picture = images.find((image) => image.path === path);
  return picture ? { path: picture.path, spoken: `Picture ${picture.name || picture.path}` } : null;
};
