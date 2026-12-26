import { describe, expect, it } from "vitest";
import { CELLS, fileLike, PHOTO, SCAN, STAINS, type FileLike } from "../testing";
import { coursesIn, speedOf, speedsFor, speedText } from "./course";
import { firstState } from "./first";
import type { LensView } from "./state";

const at = (like: FileLike, change: { view?: LensView; speed?: number } = {}) => {
  const file = fileLike(like);
  return { file, state: { ...firstState(file), ...change } };
};
const seconds = (step: number, unit = "second"): FileLike => ({
  ...STAINS,
  times: 300,
  timeAxis: { step, unit },
});

describe("what can be played", () => {
  it.each<[LensView, (string | number)[]]>([
    ["2d", [2, "time"]],
    ["slices", [2, 1, 0, "time"]],
    ["volume", ["time"]],
  ])("is what has a slider in the view, in the same order: %s", (view, courses) => {
    const { file, state } = at(CELLS, { view });
    expect(coursesIn(file, state)).toEqual(courses);
  });

  it("is nothing in a photograph", () => {
    const { file, state } = at(PHOTO);
    expect(coursesIn(file, state)).toEqual([]);
  });
});

describe("the speed", () => {
  const first = (like: FileLike, course: "time" | 2 = "time") => {
    const { file, state } = at(like);
    const speed = speedOf(file, state, course);
    return speedText(file, course, speed);
  };

  it("is the one at which the pictures were taken, if that can be watched", () => {
    expect(first(seconds(0.04))).toBe("Real time");
    expect(first(seconds(40, "millisecond"))).toBe("Real time");
    // 30 in a second, as files write it.
    expect(first(seconds(0.0333))).toBe("Real time");
    // Two seconds for a volume of the brain, and a fast camera.
    expect(first(seconds(2))).toBe("10 per second");
    expect(first(seconds(0.001))).toBe("10 per second");
    expect(first({ ...seconds(1), timeAxis: null })).toBe("10 per second");
  });

  it("is slower for a few steps, so that they last two seconds", () => {
    expect(first({ ...CELLS, times: 3 })).toBe("2 per second");
    expect(first(CELLS)).toBe("5 per second");
    expect(first(CELLS, 2)).toBe("10 per second");
    expect(first(SCAN, 2)).toBe("10 per second");
  });

  it("is the one that somebody has chosen, for everything that can be played", () => {
    const { file, state } = at(CELLS, { speed: 20 });
    expect(speedOf(file, state, "time")).toBe(20);
    expect(speedOf(file, state, 2)).toBe(20);
  });

  it("of the file takes the place of one that nobody can tell from it", () => {
    const offered = (like: FileLike) => {
      const { file, state } = at(like);
      return speedsFor(file, state, "time").map((speed) => speedText(file, "time", speed));
    };
    const [two, five, ten, twenty, thirty] = [2, 5, 10, 20, 30].map(
      (speed) => `${speed} per second`,
    );
    expect(offered(seconds(2))).toEqual([two, five, ten, twenty, thirty]);
    expect(offered(seconds(0.1))).toEqual([two, five, "Real time", twenty, thirty]);
    expect(offered(seconds(0.0333))).toEqual([two, five, ten, twenty, "Real time"]);
    expect(offered(seconds(0.08))).toEqual([two, five, ten, "Real time", twenty, thirty]);
  });

  it("that was real time for the time stands only once in the list of the slices", () => {
    const { file, state } = at({ ...CELLS, timeAxis: { step: 0.0333, unit: "second" } });
    const chosen = { ...state, speed: speedOf(file, state, "time") };
    expect(speedsFor(file, chosen, 2).map((speed) => speedText(file, 2, speed))).toEqual(
      [2, 5, 10, 20, 30].map((speed) => `${speed} per second`),
    );
  });
});
