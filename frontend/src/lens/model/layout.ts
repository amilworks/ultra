/** Where the pictures stand. */
import type { Look, Stage, Vec2, Viewport } from "../engine/protocol";
import type { Axis, LensFile } from "./source";
import type { LensState } from "./state";

/** A place for one picture on the stage, in CSS pixels from its upper left corner. */
export interface Tile {
  /** The number of the axis across the slice, or `VOLUME`. */
  id: number;
  look: Look;
  x: number;
  y: number;
  width: number;
  height: number;
}

export const VOLUME = 3;
const LOOKS: Look[] = ["x", "y", "z", "volume"];

/** Between two tiles. `space-12` of the design system. */
export const GAP = 12;
/** On a stage that is lower than this and more than one and a half times as wide as high, slices
 * are larger in one row than two by two. */
const LOW = 480;

interface Size {
  width: number;
  height: number;
}

const tile = (id: number, x: number, y: number, { width, height }: Size): Tile => ({
  id,
  look: LOOKS[id],
  x,
  y,
  width,
  height,
});

/** The tiles in the order in which they are read. */
export const layTiles = (
  { directions }: LensFile,
  { view, across }: LensState,
  stage: Size,
): Tile[] => {
  if (view === "2d") return [tile(across, 0, 0, stage)];
  if (view === "volume") return [tile(VOLUME, 0, 0, stage)];
  const ids = directions.map(({ axis }): number => axis);
  const isRow = stage.width > 1.5 * stage.height && stage.height < LOW;
  const columns = isRow ? 3 : 2;
  const rows = isRow ? 1 : 2;
  if (!isRow) ids.push(VOLUME);
  const part = (length: number, parts: number) =>
    Math.max(Math.floor((length - GAP * (parts - 1)) / parts), 1);
  const size = { width: part(stage.width, columns), height: part(stage.height, rows) };
  return ids.map((id, place) => {
    const [column, row] = [place % columns, Math.floor(place / columns)];
    return tile(id, column * (size.width + GAP), row * (size.height + GAP), size);
  });
};

export const tileAt = (tiles: Tile[], x: number, y: number): Tile | undefined =>
  tiles.find(
    (tile) => x >= tile.x && y >= tile.y && x < tile.x + tile.width && y < tile.y + tile.height,
  );

export const middleOf = ({ x, y, width, height }: Tile): Vec2 => [x + width / 2, y + height / 2];

/** The axis across the slice in a tile. `null` for the volume. */
export const axisOf = ({ id }: Tile): Axis | null => (id === VOLUME ? null : (id as Axis));

/** The pixel of the screen with which something begins that stands at this place of the page.
 * Browsers put edges on whole pixels. They place things in steps of 1/64 pixel, and what is finer
 * than that is an error of calculating. */
export const pixelAt = (place: number, pixelRatio: number): number =>
  Math.round(Math.round(place * pixelRatio * 64) / 64);

/** The place on the screen that the pictures are drawn to. */
export interface Surface extends Size {
  /** Its width and height in pixels of the screen. */
  device: Vec2;
  pixelRatio: number;
  /** As `#rrggbb`. */
  colors: {
    /** Between the tiles. */
    page: string;
    /** Around a slice. */
    slice: string;
    volume: string;
    /** Where data has not arrived. */
    pending: string;
    lines: string;
  };
}

export const toStage = (tiles: Tile[], surface: Surface): Stage => {
  const { device, pixelRatio, colors } = surface;
  return {
    size: device,
    pixelRatio,
    background: colors.page,
    pending: colors.pending,
    lines: colors.lines,
    viewports: tiles.map(
      ({ id, look, x, y, width, height }): Viewport => ({
        id,
        look,
        x,
        y,
        width,
        height,
        background: look === "volume" ? colors.volume : colors.slice,
      }),
    ),
  };
};
