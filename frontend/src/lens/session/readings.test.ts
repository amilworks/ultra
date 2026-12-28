import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LensDataError } from "../engine/client";
import type { Failure, Projection, SampleValue } from "../engine/protocol";
import { RecordingEngine } from "../testing";
import { Readings, type Place } from "./readings";

const at = (x: number, change: Partial<Place> = {}): Place => ({
  sample: [x, 0, 20],
  time: 0,
  across: 2,
  channels: [0],
  ...change,
});
const value = (physical: number | null): SampleValue => ({
  code: physical === null ? null : String(physical),
  physical,
});
const settled = () => vi.advanceTimersByTimeAsync(0);
const wait = (ms: number) => vi.advanceTimersByTimeAsync(ms);

let engine: RecordingEngine;
let readings: Readings;
/** What is on screen: the first index of the sample, and the value of each channel there. */
const words = () => {
  const reading = readings.reading.get();
  if (!reading) return null;
  const texts = reading.values.map(({ value }) => {
    if (value === undefined) return "…";
    return value ? value.physical : "–";
  });
  return [reading.sample[0], ...texts];
};
const asked = () => engine.probes.map(({ index }) => index[0]);

beforeEach(() => {
  vi.useFakeTimers();
  engine = new RecordingEngine();
  readings = new Readings(engine);
});
afterEach(() => {
  readings.close();
  vi.useRealTimers();
});

describe("the words", () => {
  it("follow the pointer at once, with … until the value has been read", async () => {
    readings.show(at(1));
    expect(words()).toEqual([1, "…"]);
    engine.probes[0].answer([value(37)]);
    await settled();
    expect(words()).toEqual([1, 37]);
  });

  it("do not flicker while values arrive quickly", async () => {
    readings.show(at(1));
    engine.probes[0].answer([value(37)]);
    await settled();
    readings.show(at(2));
    await wait(79);
    expect(words()).toEqual([1, 37]);
    engine.probes[1].answer([value(38)]);
    await settled();
    expect(words()).toEqual([2, 38]);
  });

  it("go on without the value if that takes longer", async () => {
    readings.show(at(1));
    engine.probes[0].answer([value(37)]);
    await settled();
    readings.show(at(2));
    await wait(80);
    expect(words()).toEqual([2, "…"]);
    readings.show(at(3));
    expect(words()).toEqual([3, "…"]);
  });

  it("follow a pointer that does not rest, a moment behind", async () => {
    readings.show(at(1));
    for (let x = 2; x < 10; x += 1) {
      // Each answer is there after the pointer has moved on.
      readings.show(at(x));
      const [probe] = engine.probes.slice(-1);
      probe.answer([value(100 + probe.index[0])]);
      await wait(16);
      expect(words()).toEqual([x === 2 ? 1 : x - 1, x === 2 ? 101 : 100 + x - 1]);
    }
    const [last] = engine.probes.slice(-1);
    last.answer([value(100 + last.index[0])]);
    await settled();
    expect(words()).toEqual([9, 109]);
  });

  it("are – where the value cannot be read, until it can", async () => {
    readings.show(at(1));
    engine.probes[0].fail(new Error("offline"));
    await settled();
    expect(words()).toEqual([1, "–"]);
    // Not … at every movement.
    readings.show(at(2));
    expect(words()).toEqual([1, "–"]);
    engine.probes[1].answer([value(38)]);
    await settled();
    expect(words()).toEqual([2, 38]);
  });

  it("have – for a channel that cannot be read, and the values of the others at once", async () => {
    readings.show(at(1, { channels: [0, 1, 2] }));
    const [first, lost, last] = engine.probes;
    first.answer([value(37)]);
    lost.fail(new LensDataError("damaged", "422"));
    last.answer([value(39)]);
    await settled();
    expect(words()).toEqual([1, 37, "–", 39]);
    expect(engine.probes).toHaveLength(3);
  });

  it.each<Failure>(["server", "offline"])(
    "have … for a channel in trouble (%s), and only that is asked for again",
    async (failure) => {
      readings.show(at(1, { channels: [0, 1, 2] }));
      const [first, second, third] = engine.probes;
      first.answer([value(37)]);
      second.fail(new LensDataError(failure, "500"));
      third.answer([value(39)]);
      await settled();
      expect(words()).toEqual([1, 37, "…", 39]);
      await wait(250);
      expect(engine.probes.map(({ channels }) => channels)).toEqual([[0], [1], [2], [1]]);
      engine.probes[3].answer([value(38)]);
      await settled();
      expect(words()).toEqual([1, 37, 38, 39]);
    },
  );

  it("have – for such a channel once nobody asks any more", async () => {
    readings.show(at(1, { channels: [0, 1] }));
    engine.probes[0].answer([value(37)]);
    await settled();
    for (let tries = 1; tries <= 6; tries += 1) {
      expect(engine.probes).toHaveLength(1 + tries);
      expect(words()).toEqual([1, 37, "…"]);
      engine.probes[tries].fail(new LensDataError("server", "500"));
      await wait(5000);
    }
    expect(words()).toEqual([1, 37, "–"]);
    expect(engine.probes).toHaveLength(7);
  });

  it("have each value as soon as it has been read, if that does not flicker", async () => {
    readings.show(at(1, { channels: [0, 1] }));
    engine.probes[1].answer([value(38)]);
    await settled();
    expect(words()).toEqual([1, "…", 38]);
    engine.probes[0].answer([value(37)]);
    await settled();
    expect(words()).toEqual([1, 37, 38]);
    readings.show(at(2, { channels: [0, 1] }));
    engine.probes[3].answer([value(40)]);
    await wait(79);
    expect(words()).toEqual([1, 37, 38]);
    await wait(1);
    expect(words()).toEqual([2, "…", 40]);
    engine.probes[2].answer([value(39)]);
    await settled();
    expect(words()).toEqual([2, 39, 40]);
  });

  it("follow the pointer at once beside a channel that fails", async () => {
    for (let x = 1; x < 6; x += 1) {
      readings.show(at(x, { channels: [0, 1] }));
      const [first, second] = engine.probes.slice(-2);
      first.answer([value(x)]);
      second.fail(new LensDataError("server", "500"));
      await settled();
      expect(words()).toEqual([x, x, "…"]);
    }
    // Nobody waits for the values of the places before.
    expect(engine.probes.map(({ signal }) => signal?.aborted)).toEqual([
      ...Array(8).fill(true),
      ...[false, false],
    ]);
  });

  it("follow a pointer that does not rest beside a channel without any answer, too", async () => {
    vi.spyOn(engine, "probe").mockImplementation((_, index, _across, [channel]) =>
      channel === 0 ? Promise.resolve([value(index[0])]) : new Promise(() => {}),
    );
    for (let x = 1; x < 100; x += 1) {
      readings.show(at(x, { channels: [0, 1] }));
      await wait(16);
      const [place, ...values] = words() ?? [];
      expect(values).toEqual([place, "…"]);
      // It waits 80 ms for that channel, there and at the place before.
      expect(x - Number(place)).toBeLessThanOrEqual(160 / 16);
    }
    await wait(160);
    expect(words()).toEqual([99, 99, "…"]);
  });

  it("do not take a value that comes for a place before", async () => {
    readings.show(at(1, { channels: [0, 1] }));
    await wait(80);
    readings.show(at(2, { channels: [0, 1] }));
    engine.probes[0].answer([value(37)]);
    await settled();
    expect(words()).toEqual([2, "…", "…"]);
  });

  it("are … while the server has trouble, and the value once it answers", async () => {
    readings.show(at(1));
    engine.probes[0].fail(new LensDataError("server", "502"));
    await wait(249);
    expect(words()).toEqual([1, "…"]);
    expect(engine.probes).toHaveLength(1);
    await wait(1);
    engine.probes[1].answer([value(37)]);
    await settled();
    expect(words()).toEqual([1, 37]);
  });

  it("are gone at once when there is no place any more", async () => {
    readings.show(at(1));
    readings.show(null);
    expect(words()).toBeNull();
    engine.probes[0].answer([value(37)]);
    await wait(1000);
    expect(words()).toBeNull();
    expect(engine.probes).toHaveLength(1);
  });
});

describe("questions", () => {
  it("are asked one at a time, always about the newest place", async () => {
    for (let x = 1; x < 6; x += 1) readings.show(at(x));
    expect(asked()).toEqual([1]);
    engine.probes[0].answer([value(37)]);
    await settled();
    expect(asked()).toEqual([1, 5]);
  });

  it("are not asked again about the same place", async () => {
    readings.show(at(1));
    readings.show(at(1));
    engine.probes[0].answer([value(37)]);
    await settled();
    readings.show(at(1));
    expect(asked()).toEqual([1]);
  });

  it("are asked again if something else is there now", async () => {
    readings.show(at(1));
    engine.probes[0].answer([value(37)]);
    await settled();
    readings.show(at(1), true);
    expect(asked()).toEqual([1, 1]);
    expect(words()).toEqual([1, 37]);
  });

  it("say across which axis the slice is, for all of it is made of the same data", () => {
    readings.show(at(1, { across: 0, thick: { first: 1, count: 2, projection: "mean" } }));
    expect(engine.probes.map(({ index, across }) => [index, across])).toEqual([
      [[1, 0, 20], 0],
      [[2, 0, 20], 0],
    ]);
  });

  it("make way for a newer one if they take long, which is asked first", async () => {
    readings.show(at(1));
    readings.show(at(2));
    // What both need goes on loading.
    const probe = vi.spyOn(engine, "probe").mockImplementationOnce((...question) => {
      expect(engine.probes[0].signal?.aborted).toBe(false);
      return engine.probe(...question);
    });
    await wait(80);
    expect(probe).toHaveBeenCalled();
    expect(asked()).toEqual([1, 2]);
    expect(engine.probes.map(({ signal }) => signal?.aborted)).toEqual([true, false]);
    engine.probes[0].answer([value(37)]);
    await settled();
    expect(words()).toEqual([2, "…"]);
    engine.probes[1].answer([value(38)]);
    await settled();
    expect(words()).toEqual([2, 38]);
  });

  it("may take as long as they need while the pointer rests", async () => {
    readings.show(at(1));
    await wait(10_000);
    expect(engine.probes[0].signal?.aborted).toBe(false);
    readings.show(at(2));
    expect(engine.probes[0].signal?.aborted).toBe(true);
    expect(asked()).toEqual([1, 2]);
  });

  it.each<[string, Partial<Place>]>([
    ["another slice", { sample: [1, 0, 21] }],
    ["another time", { time: 3 }],
    ["other channels", { channels: [0, 1] }],
  ])("about %s are never answered with what was asked before", async (_, change) => {
    readings.show(at(1));
    readings.show(at(1, change));
    await wait(80);
    engine.probes[0].answer([value(37)]);
    await settled();
    expect(readings.reading.get()).toMatchObject(change);
    expect(words()?.slice(1).every((word) => word === "…")).toBe(true);
    engine.probes.slice(1).forEach(({ answer }) => answer([value(38)]));
    await settled();
    expect(readings.reading.get()).toMatchObject(change);
    expect(readings.reading.get()?.values).toHaveLength(change.channels?.length ?? 1);
  });

  it("end with the file", async () => {
    readings.show(at(1));
    readings.show(at(2));
    readings.close();
    expect(engine.probes[0].signal?.aborted).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
    engine.probes[0].answer([value(37)]);
    await wait(1000);
    expect(words()).toBeNull();
    expect(engine.probes).toHaveLength(1);
  });
});

it("one place is read whatever is shown, and waits for a channel that is asked for again", async () => {
  readings.show(at(1));
  const taken = readings.take(at(2, { channels: [0, 1] }), new AbortController().signal);
  readings.show(at(3));
  const [, first, second] = engine.probes;
  first.answer([value(37)]);
  second.fail(new LensDataError("server", "500"));
  await wait(250);
  const again = engine.probes.filter(({ index, channels }) => index[0] === 2 && channels[0] === 1);
  again[1].answer([value(38)]);
  expect((await taken).values).toEqual([
    { channel: 0, value: value(37) },
    { channel: 1, value: value(38) },
  ]);
});

it("one place that nobody waits for any more has no values, not even lost ones", async () => {
  const ends = [(end: AbortController) => end.abort(), () => readings.close()];
  for (const leave of ends) {
    const end = new AbortController();
    const taken = readings.take(at(2, { channels: [0, 1] }), end.signal);
    engine.probes[engine.probes.length - 1].fail(new LensDataError("offline", "no answer"));
    await settled();
    leave(end);
    await expect(taken).rejects.toMatchObject({ name: "AbortError" });
    expect(vi.getTimerCount()).toBe(0);
  }
});

describe("over a thick slice the value is", () => {
  const read = async (projection: Projection, samples: (number | null)[]) => {
    readings.show(at(1, { thick: { first: 19, count: samples.length, projection } }));
    engine.probes.forEach(({ answer }, n) => answer([value(samples[n])]));
    await settled();
    return readings.reading.get()?.values?.[0];
  };

  it("the largest, and says where it is", async () => {
    expect(await read("maximum", [37, 310, 12])).toEqual({
      channel: 0,
      value: value(310),
      slice: 20,
    });
    expect(engine.probes.map(({ index }) => index)).toEqual([
      [1, 0, 19],
      [1, 0, 20],
      [1, 0, 21],
    ]);
  });

  it("the smallest, and says where it is", async () => {
    expect(await read("minimum", [37, 310, 12])).toMatchObject({ value: value(12), slice: 21 });
  });

  it("the average, which is nowhere", async () => {
    const average = await read("mean", [1, 2, 2]);
    expect(average?.value).toEqual({ code: "1.66667", physical: 5 / 3 });
    expect(average).not.toHaveProperty("slice");
  });

  it("taken from the samples that have one", async () => {
    expect(await read("mean", [null, 3, 5])).toMatchObject({ value: { physical: 4 } });
  });

  it("missing if none has one", async () => {
    expect(await read("maximum", [null, null])).toEqual({ channel: 0, value: value(null) });
  });

  it("unknown if one of them cannot be read", async () => {
    readings.show(at(1, { thick: { first: 19, count: 3, projection: "maximum" } }));
    engine.probes[0].answer([value(1)]);
    engine.probes[1].fail(new Error("offline"));
    engine.probes[2].answer([value(1)]);
    await settled();
    expect(words()).toEqual([1, "–"]);
  });

  it("not read from hundreds of slices, which a pointer would load as it passes", async () => {
    readings.show(at(1, { thick: { first: 0, count: 5000, projection: "maximum" } }));
    await settled();
    expect(engine.probes).toEqual([]);
    expect(words()).toEqual([1, "–"]);
  });
});
