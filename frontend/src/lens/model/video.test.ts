import { describe, expect, it } from "vitest";
import { CELLS, fileLike, PHOTO, SCAN, type FileLike } from "../testing";
import { firstState } from "./first";
import type { LensState } from "./state";
import { plansFor, planText, progressText, videoName, type Plan } from "./video";

const at = (like: FileLike, change: Partial<LensState> = {}) => {
  const file = fileLike(like);
  const state = { ...firstState(file), ...change };
  const plans = plansFor(file, state);
  const plan = (label: string): Plan => plans.find((one) => one.label === label) ?? plans[0];
  return { file, state, plans, plan };
};

describe("what can move in a video", () => {
  it.each<[string, FileLike, Partial<LensState>, string[]]>([
    ["cells in 2D", CELLS, { view: "2d" }, ["Slice", "Time"]],
    ["cells in Slices", CELLS, { view: "slices" }, ["Z", "Y", "X", "Time"]],
    ["cells in Volume", CELLS, { view: "volume" }, ["Time", "Turn"]],
    ["a scan in Slices", SCAN, { view: "slices" }, ["Axial", "Coronal", "Sagittal"]],
    ["a scan in Volume", SCAN, { view: "volume" }, ["Turn"]],
    ["a photograph", PHOTO, {}, []],
  ])("is called as in the panel: %s", (_what, like, change, labels) => {
    expect(at(like, change).plans.map(({ label }) => label)).toEqual(labels);
  });
});

it("says how much is in a video, and how long it lasts", () => {
  const { plan } = at(CELLS);
  const slices = plan("Slice");
  expect(planText(slices)).toBe("96 slices · 9.6 s");
  expect(planText({ ...slices, last: 0 })).toBe("1 slice · 0.1 s");
  expect(planText(plan("Time"))).toBe("12 time points · 2.4 s");
  expect(planText({ ...plan("Time"), last: 1249, rate: 10 })).toBe("1,250 time points · 2 min 5 s");
  expect(planText({ ...plan("Time"), last: 1199, rate: 10 })).toBe("1,200 time points · 2 min");
  expect(planText(at(SCAN, { view: "volume" }).plan("Turn"))).toBe("One turn · 8 s");
});

it("says which picture is being made", () => {
  const { plan } = at(CELLS);
  const long = { ...plan("Time"), last: 1249 };
  expect([0, 43, 1249, 1250].map((done) => progressText(long, done))).toEqual([
    "Picture 1 of 1,250",
    "Picture 44 of 1,250",
    "Picture 1,250 of 1,250",
    "Picture 1,250 of 1,250",
  ]);
});

it("has a name that says what it goes through, and where the rest stands", () => {
  const name = (like: FileLike, change: Partial<LensState>, label: string, part = {}) => {
    const { file, state, plan } = at(like, change);
    return videoName(file, state, "", { ...plan(label), ...part });
  };
  expect(name(CELLS, { time: 3 }, "Slice")).toBe("xy-1-96-time-4");
  expect(name(CELLS, {}, "Time", { first: 1, last: 4 })).toBe("xy-49-time-2-5");
  expect(name(SCAN, { view: "slices" }, "Coronal")).toBe("axial-21-coronal-1-512-sagittal-257");
  expect(name(CELLS, { view: "volume" }, "Time")).toBe("volume-time-1-12");
  expect(name(CELLS, { view: "volume", time: 3 }, "Turn")).toBe("volume-time-4-turn");
});
