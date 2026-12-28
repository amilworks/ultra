import { describe, expect, it } from "vitest";
import {
  CELLS,
  fileLike,
  FILM,
  PHOTO,
  SCAN,
  STAINS,
  UNEVEN_FILM,
  type FileLike,
} from "../testing";
import { coursesIn, pauseAfter, speedOf, speedsFor, speedText } from "./course";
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

  it("of a video is the one it was made with, also if it is slower or faster than others", () => {
    const film = (step: number) => first({ ...FILM, timeAxis: { step, unit: "second" } });
    expect([1, 1 / 24, 1 / 60].map(film)).toEqual(["Real time", "Real time", "Real time"]);
    // One picture a minute, and a camera for things that nobody can see.
    expect([60, 1 / 240].map(film)).toEqual(["10 per second", "10 per second"]);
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

describe("how long a step stays", () => {
  const pauses = (like: FileLike, speed?: number) => {
    const { file, state } = at(like, speed ? { speed } : {});
    return Array.from({ length: like.times ?? 1 }, (_, step) =>
      Math.round(pauseAfter(file, state, "time", step)),
    );
  };

  it("is what the file says of each, in real time", () => {
    // After the last one the time begins again.
    expect(pauses(UNEVEN_FILM)).toEqual([40, 40, 280, 40, 100]);
  });

  it("is the same for all at another speed, and if the file says nothing else", () => {
    expect(pauses(UNEVEN_FILM, 20)).toEqual([50, 50, 50, 50, 50]);
    expect(pauses({ ...UNEVEN_FILM, moments: undefined })).toEqual([100, 100, 100, 100, 100]);
  });
});
