/** What goes on while a hand moves over the stage with a button or a finger down. */
import type { Vec2, Vec3 } from "../../engine/protocol";
import { draggedWindow, inSteps, levelOf } from "../../model/contrast";
import { FINGER_PIXELS_PER_SLICE } from "../../model/input";
import type { Tile } from "../../model/layout";
import { setThreshold, thresholdOf } from "../../model/mask";
import { isOnTile, pixelOf } from "../../model/overlay";
import { measuredText } from "../../model/position";
import { AXES, nearestSample } from "../../model/source";
import { isBegunAt, moveEnd, putPoint, setEnd, setWindow, type Spot } from "../../model/state";
import { stepSlices, type Outcome } from "../../session/commands";
import type { LensSession } from "../../session/session";

/** One movement, from the pixel of the stage at which it began. */
export interface Drag {
  /** The pointers that are down have moved to these pixels. */
  move: (to: Vec2[]) => void;
  /** The hand lets go. Returns what there is to say about it. */
  end: () => Outcome;
  /** The movement was not meant: a second finger has come down, or a menu has opened. */
  drop: () => void;
}

const NOTHING_LEFT = { end: () => null, drop: () => {} };

/** Takes the picture along, or turns the volume. */
export const moving = (
  session: LensSession,
  { id }: Tile,
  kind: "pan" | "orbit",
  from: Vec2,
): Drag => {
  let [x, y] = from;
  return {
    ...NOTHING_LEFT,
    move: ([[nextX, nextY]]) => {
      session.gesture(id, { kind, dx: nextX - x, dy: nextY - y });
      [x, y] = [nextX, nextY];
    },
  };
};

/** Takes a slice along with a mouse, and the reading with it: what the hand holds stays the same.
 * The picture follows a frame later, so the pixel under the pointer would have the values beside
 * it as long as the hand moves. */
export const holding = (session: LensSession, tile: Tile, from: Vec2): Drag => {
  const held = session.spotIn(tile, from);
  const stop = session.report.subscribe(() => {
    const plane = session.planeOf(tile);
    const at = held && plane && pixelOf(plane.frame, held.place);
    session.setPointer(at && isOnTile(tile, at) ? at : null);
  });
  return {
    ...moving(session, tile, "pan", from),
    end: () => {
      stop();
      return null;
    },
    drop: stop,
  };
};

/** Where the middle between two fingers is, and how far they are apart. */
const gripOf = ([[ax, ay], [bx, by]]: Vec2[]) => ({
  middle: [(ax + bx) / 2, (ay + by) / 2] as Vec2,
  apart: Math.max(Math.hypot(ax - bx, ay - by), 1),
});

/** Moves the picture and zooms it, so that each of two fingers stays on what it is on. */
export const pinching = (session: LensSession, { id }: Tile, from: Vec2[]): Drag => {
  let grip = gripOf(from);
  return {
    ...NOTHING_LEFT,
    move: (to) => {
      const { middle, apart } = grip;
      grip = gripOf(to);
      const [x, y] = grip.middle;
      session.gesture(id, { kind: "pan", dx: x - middle[0], dy: y - middle[1] });
      session.gesture(id, { kind: "zoom", factor: grip.apart / apart, x, y });
    },
  };
};

/** Goes through the slices with a finger. Up is the higher number, as on a slider. */
export const throughSlices = (session: LensSession, tile: Tile, [, from]: Vec2): Drag => {
  let y = from;
  return {
    ...NOTHING_LEFT,
    move: ([[, nextY]]) => {
      const steps = Math.trunc((y - nextY) / FINGER_PIXELS_PER_SLICE);
      if (steps === 0) return;
      y -= steps * FINGER_PIXELS_PER_SLICE;
      stepSlices(session, tile, steps);
    },
  };
};

const within = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** The first and the last sample along each axis that every slice has in sight, at least one
 * pixel from its edge. */
const samplesInSight = (session: LensSession): Vec2[] => {
  const corners = session.tiles.get().flatMap((tile) => {
    const { x, y, width, height } = tile;
    const one = session.spotIn(tile, [x + 1, y + 1]);
    const other = session.spotIn(tile, [x + width - 1, y + height - 1]);
    return one && other ? [{ across: one.across, places: [one.place, other.place] }] : [];
  });
  return AXES.map((axis) => {
    const ends = corners
      .filter(({ across }) => across !== axis)
      .map(({ places }) => places.map((place) => place[axis]).sort((a, b) => a - b));
    const first = Math.max(...ends.map(([low]) => low));
    const last = Math.min(...ends.map(([, high]) => high));
    return [Math.ceil(first), Math.floor(last)];
  });
};

/** Takes the point along. It keeps its distance from the hand, and it stays in sight in all
 * slices: they would jump after it, and the one under the hand with them. */
export const movingPoint = (
  session: LensSession,
  tile: Tile,
  from: Vec2,
  point: Vec2,
): Drag => {
  const { file, state } = session;
  const inSight = samplesInSight(session);
  return {
    ...NOTHING_LEFT,
    move: ([[x, y]]) => {
      const spot = session.spotIn(tile, [x + point[0] - from[0], y + point[1] - from[1]]);
      if (!spot) return;
      const present = state.get().point;
      const next = nearestSample(file, spot.place).map((sample, axis) => {
        const [first, last] = inSight[axis];
        // Very close, not even one sample may have its middle in sight.
        const isFixed = axis === spot.across || first > last;
        return isFixed ? present[axis] : within(sample, first, last);
      });
      session.apply(putPoint(next as Vec3));
    },
  };
};

/** The place in the data that is nearest to a pixel, also when the hand has left the tile. */
const nearestSpot = (session: LensSession, tile: Tile, [x, y]: Vec2): Spot | null => {
  const spot = session.spotIn(tile, [
    within(x, tile.x, tile.x + tile.width - 1),
    within(y, tile.y, tile.y + tile.height - 1),
  ]);
  if (!spot) return null;
  const { size } = session.file;
  const place = spot.place.map((part, axis) => within(part, -0.5, size[axis] - 0.5)) as Vec3;
  return { ...spot, place };
};

/** Draws a line and measures it. If a click has set one end already, this sets the other. */
export const measuring = (session: LensSession, tile: Tile, from: Vec2): Drag => {
  const { file, state } = session;
  // A line belongs to the slice and the time where it is drawn.
  session.player.pause();
  const before = state.get().line;
  const first = nearestSpot(session, tile, from);
  if (first && !isBegunAt(before, first)) session.apply(setEnd(first));
  return {
    move: ([at]) => {
      const spot = nearestSpot(session, tile, at);
      if (spot) session.apply(moveEnd(spot));
    },
    end: () => {
      const { line } = state.get();
      if (!line || line.isDone) return null;
      session.apply(setEnd({ place: line.to, across: line.across, time: line.time }));
      return measuredText(file, line);
    },
    drop: () => session.apply((present) => ({ ...present, line: before })),
  };
};

/** Sets the contrast of the active channel, in the steps of its handles. The window at the start
 * counts, so the way back leads back to it. `null` if there is nothing to set. */
export const settingContrast = (session: LensSession, [fromX, fromY]: Vec2): Drag | null => {
  const { file, state, windows } = session;
  const { active, channels } = state.get();
  const first = channels[active]?.window;
  if (!first || !file.hasContrast) return null;
  const seen = windows.findings.get()[active]?.seen ?? null;
  const threshold = channels[active].isMask ? thresholdOf(file, state.get(), active) : null;
  const letGo = () => {
    windows.letGo();
    return null;
  };
  windows.hold();
  return {
    move: ([[x, y]]) => {
      const by = { right: x - fromX, up: fromY - y };
      if (threshold !== null) {
        // Up is brighter, as for a window: more lies above a lower threshold.
        const moved = levelOf(draggedWindow(first, seen, { ...by, right: 0 })) - levelOf(first);
        session.apply(setThreshold(active, threshold + moved));
        return;
      }
      session.apply(setWindow(active, inSteps(file, active, draggedWindow(first, seen, by))));
    },
    end: letGo,
    drop: letGo,
  };
};
