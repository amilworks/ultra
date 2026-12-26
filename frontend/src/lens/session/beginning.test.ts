import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChannelReport, Contrast, Vec2, Vec3 } from "../engine/protocol";
import { NOTHING_FOUND } from "../model/contrast";
import { toStage } from "../model/layout";
import {
  chooseView,
  setCut,
  setLook,
  setSlice,
  setTime,
  setVolume,
  setWindow,
  toggleChannel,
} from "../model/state";
import { toView } from "../model/view";
import {
  COLOR_STACK,
  contrastLike,
  ORGANS,
  reportOn,
  sessionFor,
  SURFACE,
  type FileLike,
} from "../testing";
import type { LensSession } from "./session";

const WINDOW = { low: 0, high: 1000 };
const SEEN = { name: "A", window: WINDOW, active: true };
const HIDDEN = { ...SEEN, active: false };
/** A stack that opens in slice 20, with one channel. It has fractions, so that nobody asks whether
 * they are the numbers of objects. */
const STACK: FileLike = { size: [512, 512, 40], dataType: "float32", channels: [SEEN] };
/** The same without a window in the file. */
const UNKNOWN: FileLike = { ...STACK, channels: [{ name: "A" }] };
/** A stain, and a bright field that the file does not show at first. */
const CELLS: FileLike = {
  ...STACK,
  channels: [SEEN, HIDDEN],
};

const settled = () => vi.advanceTimersByTimeAsync(0);
const nextFrame = () => vi.advanceTimersByTimeAsync(20);
const EMPTY: Partial<ChannelReport> = { range: [7, 7] };

/** Everything in sight has arrived. The channels are like this, or like the one of their number. */
const see = async (
  session: LensSession,
  like: Partial<ChannelReport> | Partial<ChannelReport>[],
  change: { fitted?: boolean } = {},
) => {
  const whole = reportOn(session);
  const viewports = whole.viewports.map((viewport) => ({
    ...viewport,
    ...change,
    channels: viewport.channels.map((one) => ({
      ...one,
      ...(Array.isArray(like) ? like[one.channel] : like),
    })),
  }));
  session.onReport({ ...whole, viewports });
  await settled();
};

const found = (middle: Vec3 | null, outside: number | null = 0): Contrast =>
  contrastLike(WINDOW, { middle, outside });
const NOTHING = null as unknown as Contrast;

const open = (like: FileLike) => {
  const all = sessionFor(like);
  const { session, engine } = all;
  return {
    ...all,
    state: () => session.state.get(),
    /** Answers all that has been asked about the samples. */
    say: async (contrast: Contrast) => {
      for (const { answer } of engine.contrasts.splice(0)) answer(contrast);
      await settled();
    },
  };
};

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("a slice in which there is nothing", () => {
  it.each([
    ["has a window", STACK],
    ["has none", UNKNOWN],
  ])("is left for one with something in it, where the file %s", async (_, like) => {
    const { session, engine, say, state } = open(like);
    expect(state().point[2]).toBe(20);
    await see(session, EMPTY);
    expect(engine.contrasts.map(({ channel }) => channel)).toEqual([0]);
    await say(found([200, 210, 31]));
    expect(state().point).toEqual([256, 256, 31]);
  });

  it("is left once at most, even if there is nothing in the other one", async () => {
    const { session, say, state } = open(STACK);
    await see(session, EMPTY);
    await say(found([200, 210, 31]));
    await see(session, EMPTY);
    session.apply(setSlice(2, 20));
    await see(session, EMPTY);
    expect(state().point[2]).toBe(20);
  });

  it("stays if there is nothing anywhere at this time, or if nobody can tell", async () => {
    const { session, say, state } = open(STACK);
    await see(session, EMPTY);
    await say(found(null));
    expect(state().point[2]).toBe(20);
    const other = open(STACK);
    await see(other.session, EMPTY);
    other.engine.contrasts[0].fail(new Error("too large"));
    await settled();
    await see(other.session, EMPTY);
    expect(other.state().point[2]).toBe(20);
    expect(other.engine.contrasts).toHaveLength(1);
  });

  it("is judged when all of it is there, and in sight", async () => {
    const { session, engine } = open(STACK);
    await see(session, { ...EMPTY, pending: 1 });
    await see(session, { ...EMPTY, failed: 1 });
    await see(session, EMPTY, { fitted: false });
    expect(engine.contrasts).toEqual([]);
    await see(session, EMPTY);
    expect(engine.contrasts).toHaveLength(1);
  });

  it.each([
    ["another slice", setSlice(2, 21)],
    ["another time point", setTime(1)],
    ["another channel", toggleChannel(1)],
  ])("stays once somebody has chosen %s", async (_, edit) => {
    const { session, engine } = open({ ...CELLS, times: 3 });
    session.apply(edit);
    await see(session, EMPTY);
    expect(engine.contrasts).toEqual([]);
  });

  it("stays if there was something in the first one", async () => {
    const { session, engine } = open(STACK);
    await see(session, { range: [0, 9] });
    await see(session, EMPTY);
    expect(engine.contrasts).toEqual([]);
  });

  it("stays in a file that was open before", async () => {
    const { session, engine } = sessionFor(STACK, {}, undefined, { isNew: false });
    await see(session, EMPTY);
    expect(engine.contrasts).toEqual([]);
  });

  it.each([
    ["stays where somebody has chosen it", 25, 25],
    ["is left as well where nobody has chosen one", 20, 31],
  ])("%s in the file before", async (_, before, after) => {
    const { session, engine } = sessionFor(STACK, { point: [256, 256, before] });
    await see(session, EMPTY);
    engine.contrasts[0].answer(found([200, 210, 31]));
    await settled();
    expect(session.state.get().point[2]).toBe(after);
  });
});

describe("a slice of labels in which there is nothing", () => {
  const ORGAN = { low: 0, high: 5 };
  const places = { middle: [200, 210, 31] as Vec3, outside: 0 };

  it("is left if they opened by themselves, because somebody has looked at them", async () => {
    const known = { ...NOTHING_FOUND, seen: ORGAN, places };
    const { session, engine } = sessionFor(ORGANS, {}, [known]);
    await see(session, EMPTY);
    expect(session.state.get().point).toEqual([256, 256, 31]);
    expect(engine.contrasts).toEqual([]);
  });

  it("stays if the file has said that they are labels, because nobody has", async () => {
    const { session, engine } = sessionFor(ORGANS);
    await see(session, EMPTY);
    expect(session.state.get().point[2]).toBe(20);
    expect(engine.contrasts).toEqual([]);
  });
});

describe("channels in which there is nothing", () => {
  it("get the next one of the file beside them, which is the one to be set then", async () => {
    const { session, say, state } = open(CELLS);
    expect(state().shown).toEqual([0]);
    await see(session, EMPTY);
    await say(NOTHING);
    expect(state()).toMatchObject({ shown: [0, 1], active: 1 });
  });

  it("get another one if that is empty, too, and then perhaps another slice", async () => {
    const { session, say, state } = open({ ...STACK, channels: [SEEN, HIDDEN, HIDDEN] });
    await see(session, EMPTY);
    await say(NOTHING);
    expect(state().shown).toEqual([0, 1]);
    await see(session, EMPTY);
    await say(NOTHING);
    expect(state().shown).toEqual([0, 1, 2]);
    await see(session, EMPTY);
    await say(found([200, 210, 31]));
    expect(state()).toMatchObject({ shown: [0, 1, 2], active: 2, point: [256, 256, 31] });
  });

  it("stay alone if one of them has something in another slice", async () => {
    const { session, say, state } = open(CELLS);
    await see(session, EMPTY);
    await say(found([200, 210, 31]));
    expect(state().shown).toEqual([0]);
  });

  it("stay alone where there is no other one", async () => {
    const { session, say, state } = open(STACK);
    const before = state();
    await see(session, EMPTY);
    await say(NOTHING);
    await see(session, EMPTY);
    expect(state()).toBe(before);
  });
});

describe("a volume that is bright at its outer faces", () => {
  let isNegative = false;
  beforeEach(() => {
    isNegative = false;
  });
  /** Opens a volume, and says what is at its outer faces. */
  const openVolume = async (like: FileLike, ...outside: (number | null)[]) => {
    const { session, engine, state } = open(like);
    if (isNegative) session.apply(setLook(0, { invert: true }));
    await see(session, { range: [0, 1000] as Vec2 });
    expect(engine.contrasts).toEqual([]);
    session.apply(chooseView("volume"));
    engine.contrasts.splice(0).forEach(({ answer }, n) => answer(found([1, 1, 1], outside[n])));
    await settled();
    return { session, engine, state, mode: () => state().volume.mode };
  };

  it("is seen as an average, which shows what is within", async () => {
    expect((await openVolume(STACK, 750)).mode()).toBe("mean");
    expect((await openVolume(STACK, 749)).mode()).toBe("maximum");
    expect((await openVolume(STACK, null)).mode()).toBe("maximum");
  });

  it("gets the other style in one step", async () => {
    const { session, engine } = open(STACK);
    session.apply(chooseView("volume"));
    const apply = vi.spyOn(session, "apply");
    engine.contrasts[0].answer(found([1, 1, 1], 900));
    await settled();
    expect(apply).toHaveBeenCalledTimes(1);
  });

  it("is one with low values there, if those are bright", async () => {
    isNegative = true;
    expect((await openVolume(STACK, 750)).mode()).toBe("maximum");
    expect((await openVolume(STACK, 250)).mode()).toBe("mean");
  });

  it("is so in all channels, or in all three colours", async () => {
    const two = { ...STACK, channels: [SEEN, SEEN] };
    expect((await openVolume(two, 900, 900)).mode()).toBe("mean");
    expect((await openVolume(two, 900, 100)).mode()).toBe("maximum");
    const picture = { ...COLOR_STACK, channels: Array(3).fill({ window: WINDOW }) };
    expect((await openVolume(picture, 900, 900, 900)).mode()).toBe("mean");
    expect((await openVolume(picture, 900, 100, 900)).mode()).toBe("composite");
  });

  it("keeps the style that somebody has chosen, also once it was corrected", async () => {
    const { session, engine } = open(STACK);
    session.apply(setVolume({ mode: "surface" }));
    session.apply(chooseView("volume"));
    expect(engine.contrasts).toEqual([]);
    const { session: other, mode } = await openVolume(STACK, 900);
    other.apply(setVolume({ mode: "maximum" }));
    other.apply(chooseView("2d"));
    other.apply(chooseView("volume"));
    expect(mode()).toBe("maximum");
  });

  it.each([
    ["how dense it is", setVolume({ density: 4 })],
    ["what is hidden", setVolume({ floor: { part: 0.5 } })],
    ["where it is cut", setCut(2, [10, 39])],
  ])("stays solid once somebody has set %s", async (_, edit) => {
    const colors = Array(3).fill({ window: WINDOW });
    const { session, say, state } = open({ ...COLOR_STACK, channels: colors });
    session.apply(chooseView("volume"));
    session.apply(edit);
    await say(found([1, 1, 1], 900));
    expect(state().volume.mode).toBe("composite");
  });

  it("keeps its style if it holds labels, which are solid in any", async () => {
    const like = { ...ORGANS, channels: [{ window: { low: 0, high: 5 } }] };
    const known = { ...NOTHING_FOUND, places: { middle: null, outside: 5 } };
    const { session } = sessionFor(like, {}, [known]);
    const { mode } = session.state.get().volume;
    session.apply(chooseView("volume"));
    expect(session.state.get().volume.mode).toBe(mode);
  });

  it("is judged once: another contrast does not change the style", async () => {
    const { session, mode } = await openVolume(STACK, 100);
    session.apply(setWindow(0, { low: 0, high: 100 }));
    expect(mode()).toBe("maximum");
  });

  it.each([
    ["volume", "before"],
    ["volume", "after"],
    ["slices", "before"],
    ["slices", "after"],
  ] as const)(
    "is drawn as an average in %s, if its samples were known %s that was chosen",
    async (view, when) => {
      const { session, engine, say, state } = open(UNKNOWN);
      await see(session, { range: [0, 1000] });
      if (when === "before") await say(found([1, 1, 1], 900));
      await nextFrame();
      engine.told.length = 0;
      session.apply(chooseView(view));
      if (when === "after") await say(found([1, 1, 1], 900));
      session.apply(setWindow(0, { low: 5, high: 6 }));
      await nextFrame();
      expect(state()).toMatchObject({ view, volume: { mode: "mean" } });
      expect(engine.told).toEqual([
        { stage: toStage(session.tiles.get(), SURFACE) },
        { view: toView(session.file, state(), "neurological") },
      ]);
    },
  );
});
