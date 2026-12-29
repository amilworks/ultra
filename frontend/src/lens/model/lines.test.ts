import { describe, expect, it } from "vitest";
import { CELLS, COLOR_STACK, fileLike, SCAN, sessionFor, type FileLike } from "../testing";
import { firstState } from "./first";
import { barsOver, factorAt, lineOver, stepOf, thresholdLine } from "./lines";
import { all, setLook, setVolume, setWindow, toggleChannel, type Edit } from "./state";

const whole = fileLike(SCAN);
const fractions = fileLike({ size: [64, 64, 1], dataType: "float32" });

describe("the line over values", () => {
  it("has steps that are too small to be seen, and whole where the file has whole numbers", () => {
    expect(lineOver(whole, 0, { low: -40, high: 120 })).toEqual({ min: -40, max: 120, step: 1 });
    expect(lineOver(whole, 0, { low: 0, high: 40_000 }).step).toBe(100);
    expect(lineOver(fractions, 0, { low: 0, high: 1 }).step).toBe(0.001);
  });

  it("ends at steps, so that every value on it is round, and reaches over the whole range", () => {
    expect(lineOver(whole, 0, { low: -1.5, high: 41_234 })).toEqual({
      min: -100,
      max: 41_300,
      step: 100,
    });
    expect(lineOver(fractions, 0, { low: 0.00012, high: 0.9999 })).toEqual({
      min: 0,
      max: 1,
      step: 0.001,
    });
  });
});

describe("the bars", () => {
  /** What the engine counts if there is one sample of every whole number. */
  const countEach = ({ low, high }: { low: number; high: number }, parts: number): number[] => {
    const counts = Array.from({ length: parts }, () => 0);
    for (let value = Math.ceil(low); value <= high; value += 1) {
      const part = Math.floor(((value - low) / (high - low)) * parts);
      counts[Math.min(part, parts - 1)] += 1;
    }
    return counts;
  };

  it.each([
    { low: 0, high: 300 },
    // Just as many parts as from the first number to the last.
    { low: 0, high: 128 },
    { low: -40, high: 120 },
    { low: 0.5, high: 259.5 },
    { low: -1021, high: 1499 },
  ])("are even where whole numbers are even, over %o", (range) => {
    const counts = countEach(range, 128);
    // Some parts hold more numbers than others.
    expect(new Set(counts).size).toBeGreaterThan(1);
    const bars = barsOver(whole, 0, range, counts);
    expect(new Set(bars?.counts)).toEqual(new Set([1]));
    expect(bars).toMatchObject({ from: range.low, to: range.high });
  });

  it.each([
    { low: -0.5, high: 3, numbers: 4, from: -0.5, to: 3.5 },
    { low: 96.2, high: 100, numbers: 4, from: 96.5, to: 100.5 },
    { low: 0.2, high: 1.2, numbers: 1, from: 0.5, to: 1.5 },
  ])(
    "are one for each whole number, in the middle of its value, where the parts are finer: %o",
    ({ numbers, from, to, ...range }) => {
      const counts = countEach(range, 128).map((count, part) => count * (part + 1));
      const bars = barsOver(whole, 0, range, counts);
      expect(bars?.counts).toHaveLength(numbers);
      expect(bars?.counts).toEqual(counts.filter(Boolean));
      expect(bars).toMatchObject({ from, to });
    },
  );

  it("are not there between two whole numbers, and are left alone for fractions", () => {
    const range = { low: 0.2, high: 0.8 };
    const counts = Array.from({ length: 128 }, (_, part) => part);
    expect(barsOver(whole, 0, range, counts)).toBeNull();
    expect(barsOver(fractions, 0, range, counts)).toEqual({ counts, from: 0.2, to: 0.8 });
  });
});

describe("a factor", () => {
  it("is as far from once when it is twice as when it is half, and is round", () => {
    expect(factorAt(0)).toBe(1);
    expect(stepOf(2)).toBe(-stepOf(0.5));
    expect(factorAt(stepOf(2))).toBe(2);
    expect(factorAt(stepOf(0.5))).toBe(0.5);
    expect(factorAt(20)).toBe(10);
  });

  it("comes back to its step", () => {
    for (let step = -30; step <= 30; step += 1) expect(stepOf(factorAt(step))).toBe(step);
  });
});

describe("the line of a threshold", () => {
  const file = fileLike(CELLS);
  /** The line after some changes of a file in which three channels are shown. */
  const after = (...edits: Edit[]) => {
    const state = all(...edits)(firstState(file), file);
    return thresholdLine(file, state, state.volume.floor);
  };
  /** Only the first channel is shown. */
  const alone = [toggleChannel(1), toggleChannel(2)];
  const from = (low: number, high: number) => setWindow(0, { low, high });

  it("is a part of the brightness while several channels are shown", () => {
    expect(after()).toEqual({ channel: null, value: 0.08, min: 0, max: 1, step: 0.01 });
  });

  it("runs over the window in values of the file while one channel is shown", () => {
    // 8 percent of the way from 100 to 1100.
    const line = { channel: 0, value: 180, min: 100, max: 1100, step: 1 };
    expect(after(...alone, from(100, 1100))).toEqual(line);
  });

  it("runs over the window that the three colours of a picture share", () => {
    const { session, file: stack } = sessionFor(COLOR_STACK);
    session.apply(setWindow(0, { low: 0, high: 50 }));
    const state = session.state.get();
    const line = { channel: 0, value: 4, min: 0, max: 50, step: 1 };
    expect(thresholdLine(stack, state, state.volume.floor)).toEqual(line);
  });

  it("keeps a value that was set when the contrast changes", () => {
    const set = [...alone, from(100, 1100), setVolume({ floor: { channel: 0, value: 300 } })];
    const wider = { channel: 0, value: 300, min: 0, max: 2000 };
    expect(after(...set, from(0, 2000))).toMatchObject(wider);
    expect(after(...set, from(0, 2000), setLook(0, { gamma: 2 }))).toMatchObject(wider);
  });

  it("says where it is drawn if the window does not reach a value that was set", () => {
    const set = [...alone, from(100, 1100), setVolume({ floor: { channel: 0, value: 300 } })];
    expect(after(...set, from(500, 2000)).value).toBe(500);
    expect(after(...set, from(0, 80)).value).toBe(80);
    // The value itself is not forgotten.
    expect(after(...set, from(500, 2000), from(0, 2000)).value).toBe(300);
  });

  it("says a value of one channel as a part when another one is shown with it", () => {
    const set = [...alone, from(0, 2000), setVolume({ floor: { channel: 0, value: 300 } })];
    expect(after(...set, toggleChannel(1))).toMatchObject({ channel: null, value: 0.15 });
  });

  it("is where another channel is as bright when only that one is shown", () => {
    const other = sessionFor(CELLS, { shown: [1], active: 1 }).session;
    // A quarter of the way from 100 to 2000, and then from 50 to 900, which has whole numbers.
    other.apply(setVolume({ floor: { channel: 0, value: 575 } }));
    const state = other.state.get();
    const { channel, value } = thresholdLine(file, state, state.volume.floor);
    expect([channel, value]).toEqual([1, 263]);
  });

  it("has fractions where the file has some", () => {
    const like: FileLike = {
      size: [64, 64, 20],
      dataType: "float32",
      channels: [{ window: { low: 0, high: 2 } }],
    };
    const state = sessionFor(like).session.state.get();
    // 8 percent of the way from 0 to 2.
    expect(thresholdLine(fileLike(like), state, state.volume.floor).value).toBeCloseTo(0.16, 9);
  });
});
