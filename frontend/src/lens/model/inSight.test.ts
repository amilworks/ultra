import { describe, expect, it } from "vitest";
import type { PlaneReport, Report } from "../engine/protocol";
import { CELLS, fileLike, reportOn, sessionFor } from "../testing";
import { inSight } from "./inSight";
import type { Tile } from "./layout";
import { wholeCut } from "./state";

const file = fileLike({ size: [100, 80, 30] });
const TILE: Tile = { id: 2, look: "z", x: 0, y: 0, width: 40, height: 20 };

/** What is said about a slice, or about the volume without one. */
const report = (id: number, plane: PlaneReport | null, level = 0): Report => {
  const { session } = sessionFor(CELLS);
  const whole = reportOn(session, { shown: { time: 3, slices: [0, 0, 0] } });
  const [viewport] = whole.viewports;
  const detail = { ...viewport.detail, level };
  return { ...whole, viewports: [{ ...viewport, id, plane, detail }] };
};
const slice = (frame: PlaneReport["frame"], slices: PlaneReport["slices"]): PlaneReport => ({
  frame,
  slices,
  edges: null,
  fromVolume: false,
});
const look = (tile: Tile, plane: PlaneReport | null, cut = wholeCut(file)) => {
  const state = sessionFor(CELLS).session.state.get();
  return inSight(file, { ...state.volume, cut }, report(tile.id, plane, 1), tile);
};

describe("what is in sight of a slice", () => {
  it("is every sample of which a pixel shows a part", () => {
    // Half a sample for each pixel. The first one begins in the middle of sample 10.
    const plane = slice({ origin: [10, 19.5, 0], du: [0.5, 0, 0], dv: [0, 0.5, 0] }, [7, 1]);
    expect(look(TILE, plane)).toEqual({ time: 3, level: 1, from: [10, 20, 7], to: [31, 30, 8] });
  });

  it("is no sample that only touches it, whatever rounding makes of an edge", () => {
    for (const noise of [-1e-9, 0, 1e-9]) {
      const origin: [number, number, number] = [19.5 + noise, 9.5 + noise, 0];
      const plane = slice({ origin, du: [1, 0, 0], dv: [0, 1, 0] }, [7, 1]);
      expect(look(TILE, plane)).toMatchObject({ from: [20, 10, 7], to: [60, 30, 8] });
    }
  });

  it("is the same where an axis runs to the left or up", () => {
    const plane = slice({ origin: [59.5, 29.5, 0], du: [-1, 0, 0], dv: [0, -1, 0] }, [7, 1]);
    expect(look(TILE, plane)).toMatchObject({ from: [20, 10, 7], to: [60, 30, 8] });
  });

  it("lies across x as well, beside other pictures, and over all slices shown as one", () => {
    // z runs to the right. The picture begins 52 pixels from the corner of the stage.
    const tile: Tile = { id: 0, look: "x", x: 52, y: 0, width: 40, height: 20 };
    const plane = slice({ origin: [0, 9.5, -26.5], du: [0, 0, 0.5], dv: [0, 1, 0] }, [40, 5]);
    expect(look(tile, plane)).toMatchObject({ from: [40, 10, 0], to: [45, 30, 20] });
  });

  it("ends where the data ends", () => {
    const plane = slice({ origin: [-20, 70, 0], du: [5, 0, 0], dv: [0, 5, 0] }, [0, 1]);
    expect(look(TILE, plane)).toMatchObject({ from: [0, 70, 0], to: [100, 80, 1] });
  });

  it("is nothing if the picture was moved away, or its level has no samples there", () => {
    const frame = { origin: [100, 0, 0], du: [1, 0, 0], dv: [0, 1, 0] } as PlaneReport["frame"];
    expect(look(TILE, slice(frame, [0, 1]))).toBeNull();
    expect(look(TILE, slice({ ...frame, origin: [0, 0, 0] }, [0, 0]))).toBeNull();
  });
});

it("in the volume it is what the cutaway has left", () => {
  const tile: Tile = { id: 3, look: "volume", x: 0, y: 0, width: 40, height: 20 };
  expect(look(tile, null)).toMatchObject({ from: [0, 0, 0], to: [100, 80, 30] });
  const cut: ReturnType<typeof wholeCut> = [
    [0, 99],
    [40, 79],
    [5, 5],
  ];
  expect(look(tile, null, cut)).toMatchObject({ from: [0, 40, 5], to: [100, 80, 6] });
});

it("is nothing before there is a picture", () => {
  const { volume } = sessionFor(CELLS).session.state.get();
  expect(inSight(file, volume, null, TILE)).toBeNull();
  expect(inSight(file, volume, report(1, null), TILE)).toBeNull();
});
