/** What is drawn over the pictures, as paths of an SVG. Everything is in CSS pixels. */
import type { Vec2 } from "../../engine/protocol";
import type { Tile } from "../../model/layout";

/** `radius-card` of the design system. */
const CORNER = 12;

/** Rounds the corners of the tiles: the canvas is one rectangle, so these pieces cover them.
 * The outer corners are those of the stage, which has its own. */
export const cornersPath = (tiles: Tile[]): string => {
  const width = Math.max(...tiles.map((tile) => tile.x + tile.width));
  const height = Math.max(...tiles.map((tile) => tile.y + tile.height));
  const pieces = tiles.flatMap((tile) => {
    const [left, top] = [tile.x, tile.y];
    const [right, bottom] = [left + tile.width, top + tile.height];
    // For each corner the way into the tile, across and down.
    return [
      { x: left, y: top, across: 1, down: 1 },
      { x: right, y: top, across: -1, down: 1 },
      { x: right, y: bottom, across: -1, down: -1 },
      { x: left, y: bottom, across: 1, down: -1 },
    ].filter(({ x, y }) => !((x === 0 || x === width) && (y === 0 || y === height)));
  });
  return pieces
    .map(({ x, y, across, down }) => {
      const turn = across === down ? 0 : 1;
      const end = `${x} ${y + down * CORNER}`;
      return `M${x} ${y}H${x + across * CORNER}A${CORNER} ${CORNER} 0 0 ${turn} ${end}Z`;
    })
    .join("");
};

/** A cross whose middle is free, so that it does not hide what it stands on. It stands in the
 * middle of a pixel, where thin lines are sharp. */
export const crossPath = (at: Vec2, { free, arm }: { free: number; arm: number }): string => {
  const [x, y] = at.map((part) => Math.floor(part) + 0.5);
  const [inner, outer] = [free, free + arm];
  return [
    `M${x - outer} ${y}H${x - inner}`,
    `M${x + inner} ${y}H${x + outer}`,
    `M${x} ${y - outer}V${y - inner}`,
    `M${x} ${y + inner}V${y + outer}`,
  ].join("");
};

/** Half as long as the short lines at the ends of a measured one. */
const TICK = 5;

/** A line with a short one across each of its ends. One without a length is a small cross. */
export const measurePath = ([ax, ay]: Vec2, [bx, by]: Vec2): string => {
  const length = Math.hypot(bx - ax, by - ay);
  if (length === 0) return `M${ax - TICK} ${ay}h${2 * TICK}M${ax} ${ay - TICK}v${2 * TICK}`;
  const [x, y] = [((ay - by) / length) * TICK, ((bx - ax) / length) * TICK];
  const across = (px: number, py: number) => `M${px - x} ${py - y}L${px + x} ${py + y}`;
  return `M${ax} ${ay}L${bx} ${by}${across(ax, ay)}${across(bx, by)}`;
};

/** About as large as a length in words is. */
const LABEL = { letter: 7, padding: 16, height: 24 };
/** Between the label and the end of the line. */
const SPACE = 10;
/** Along the edges of a tile stand its name, the zoom and the scale. */
const EDGE = { side: 12, top: 60 };
/** In the middle of the right edge a patient has a letter. */
const LETTER = { width: 28, height: 24, gap: 4 };

const within = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** Where the middle of the label stands: beyond the end of the line. Where there is no room for
 * that it stands beside the end, on the side that the line does not come from. */
export const labelPlace = (
  [ax, ay]: Vec2,
  [bx, by]: Vec2,
  label: string,
  tile: { width: number; height: number },
): Vec2 => {
  const [right, down] = [bx - ax, by - ay];
  const half = (label.length * LABEL.letter + LABEL.padding) / 2;
  const [reachX, reachY] = [half + SPACE, LABEL.height / 2 + SPACE];
  const inTile = ([x, y]: Vec2): Vec2 => {
    const row = within(y, EDGE.top + LABEL.height / 2, tile.height - EDGE.top - LABEL.height / 2);
    const apart = (LETTER.height + LABEL.height) / 2 + LETTER.gap;
    const letter = Math.abs(row - tile.height / 2) < apart ? LETTER.width + LETTER.gap : 0;
    return [within(x, EDGE.side + half, tile.width - EDGE.side - letter - half), row];
  };
  const steps = Math.min(reachX / Math.abs(right), reachY / Math.abs(down));
  const beyond: Vec2 = [bx + right * steps, by + down * steps];
  const [x, y] = inTile(beyond);
  if (x === beyond[0] && y === beyond[1]) return beyond;
  return inTile([bx + (right < 0 ? -reachX : reachX), by + (down > 0 ? reachY : -reachY)]);
};
