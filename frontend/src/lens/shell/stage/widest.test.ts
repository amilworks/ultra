import { describe, expect, it } from "vitest";
import type { SampleValue, Vec2, Vec3 } from "../../engine/protocol";
import { positionText, valueText } from "../../model/reading";
import type { Thick } from "../../session/readings";
import { CELLS, fileLike, PHOTO, reportOn, SCAN, sessionFor, type FileLike } from "../../testing";
import { partsOf, widestPosition, widestValues } from "./widest";

const longest = (texts: string[]) => Math.max(...texts.map(({ length }) => length));

it.each([
  ["for each axis of the data", "128.4, 75.0 µm", ["128.4,", "75.0 µm"]],
  ["for each axis of a patient", "L 12.3  P 45.1  S 20.0 mm", ["L 12.3", "P 45.1", "S 20.0 mm"]],
])("a position has a part %s, and the unit belongs to the last", (_, position, parts) => {
  expect(partsOf(position)).toEqual(parts);
});

it.each([
  ["a patient", { ...SCAN, indexToWorld: [0.5, 0, 0, 0, 0.5, 0, 0, 0, 5, -120, -9, -1000] }],
  ["cells", CELLS],
  ["a picture without a unit", PHOTO],
])("no part of a position in %s is longer than its room", (_, like: FileLike) => {
  const file = fileLike(like);
  const rooms = widestPosition(file);
  for (let step = 0; step < 200; step += 1) {
    const sample = file.size.map((samples) => (step * 37) % samples) as Vec3;
    partsOf(positionText(file, sample)).forEach((words, part) => {
      expect(words.length).toBeLessThanOrEqual(longest(rooms[part]));
    });
  }
});

describe("the room for a value", () => {
  const room = (like: FileLike, range: Vec2 | null, thick?: Thick) => {
    const { session, file } = sessionFor(like);
    const [channel] = reportOn(session).viewports[0].channels;
    return widestValues(file, { ...channel, range }, { across: 2, thick });
  };
  const text = (like: FileLike, physical: number, slice?: number) => {
    const value: SampleValue = { code: String(physical), physical };
    return valueText(fileLike(like), 0, value, slice);
  };

  it("is that of the smallest and of the largest one in sight, with its unit", () => {
    expect(room(SCAN, [-1000, 200])).toEqual(["-1000 HU", "200 HU"]);
    expect(room(SCAN, [0, 0])).toEqual(["0 HU"]);
  });

  it("is enough for six digits where values are not whole, also if all of them are small", () => {
    const like = { ...SCAN, dataType: "float32" };
    const isEnough = (range: Vec2, value: number) =>
      longest(room(like, range)) >= text(like, value).length;
    expect(isEnough([0, 900], 123.456789)).toBe(true);
    expect(isEnough([-1, 1], -0.123456789)).toBe(true);
    expect(isEnough([0, 0.004], 0.00123456789)).toBe(true);
    expect(room(like, [0, 0])).toEqual(["0.123456 HU"]);
  });

  it("is enough for the slice where the value of a thick slice is", () => {
    const thick: Thick = { first: 0, count: 8, projection: "maximum" };
    expect(room(SCAN, [0, 1200], thick)).toContain(text(SCAN, 1200, 39));
    // An average is nowhere, and not whole.
    expect(room(SCAN, [0, 1200], { ...thick, projection: "mean" })).toEqual(["0.123456 HU"]);
  });

  it("is enough for the words that there is none, in a file with such samples", () => {
    const { session, file } = sessionFor(CELLS);
    const { opened } = file;
    const withGaps = { ...file, opened: { ...opened, info: { ...opened.info, noData: 0 } } };
    const [channel] = reportOn(session).viewports[0].channels;
    const words = (of: typeof file) =>
      widestValues(of, { ...channel, range: [0, 9] }, { across: 2 });
    expect(words(file)).toEqual(["0", "9"]);
    expect(words(withGaps)).toEqual(["0", "9", "No data"]);
  });

  it("is none as long as nothing is known about the channel", () => {
    expect(room(SCAN, null)).toEqual([]);
  });
});
