import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LensDataError } from "../engine/client";
import type { ChannelReport, Contrast, DisplayWindow, Vec2 } from "../engine/protocol";
import { NOTHING_FOUND } from "../model/contrast";
import {
  chooseActive,
  chooseDirection,
  chooseView,
  setCut,
  setLook,
  setSlice,
  setWindow,
  toggleChannel,
} from "../model/state";
import {
  COLOR_STACK,
  contrastLike,
  DEEP_PHOTO,
  FILM,
  ORGANS,
  PHOTO,
  reportOn,
  SCAN,
  sessionFor,
  type FileLike,
  type RecordingEngine,
} from "../testing";
import type { LensSession } from "./session";

/** Two channels without a window in the file. */
const DIM: FileLike = { size: [512, 512, 40], channels: [{ name: "A" }, { name: "B" }] };
const ONE: FileLike = { ...DIM, channels: [{ name: "A" }] };
/** The whole range of 16 bits. */
const WHOLE: DisplayWindow = { low: 0, high: 65_535 };

const windowOf = (session: LensSession, channel = 0) => session.state.get().channels[channel];
const searched = (session: LensSession) => session.windows.searches.get().map(({ name }) => name);
const settled = () => vi.advanceTimersByTimeAsync(0);
const wait = (ms: number) => vi.advanceTimersByTimeAsync(ms);

/** A report in which every channel in sight is like this. */
const report = (session: LensSession, change: Partial<ChannelReport>) => {
  const whole = reportOn(session);
  const viewports = whole.viewports.map((viewport) => ({
    ...viewport,
    channels: viewport.channels.map((channel) => ({ ...channel, ...change })),
  }));
  session.onReport({ ...whole, viewports });
};
const loading = (session: LensSession, range: Vec2 | null = null) =>
  report(session, { pending: 2, covered: false, range });
const loaded = (session: LensSession, range: Vec2 | null = [100, 900]) =>
  report(session, { range });
const failed = (session: LensSession) =>
  report(session, { failed: 4, covered: false, range: null });

const found = (low: number, high: number, range = { low: 0, high: 4095 }): Contrast =>
  contrastLike({ low, high }, { range });
/** What a glance says if there is more to look at. */
const glimpse = (low: number, high: number, range = { low: 0, high: 4095 }): Contrast => ({
  ...found(low, high, range),
  isFinal: false,
});
const NONE = null as unknown as Contrast;
/** A window that stays, and one for now. */
const final = (low: number, high: number) => ({ window: { low, high }, isProvisional: false });
const forNow = (low: number, high: number) => ({ window: { low, high }, isProvisional: true });
/** The channels that are looked at, in the order of the questions. */
const asked = (engine: RecordingEngine, isGlance: boolean) =>
  engine.contrasts.filter((one) => one.isGlance === isGlance).map(({ channel }) => channel);

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("a channel without a window in the file", () => {
  it("is glanced at once, before anything of it has arrived", async () => {
    const { session, engine } = sessionFor(DIM);
    loading(session);
    loading(session, [100, 200]);
    expect(asked(engine, true)).toEqual([0, 1]);
    engine.contrasts[1].answer(found(20, 30));
    await settled();
    expect(windowOf(session, 0).window).toBeNull();
    expect(windowOf(session, 1)).toMatchObject(final(20, 30));
    // Nothing else is there to look at, and this is what Auto stands for.
    expect(session.windows.findings.get()[1].auto).toEqual({ low: 20, high: 30 });
    loaded(session);
    await settled();
    expect(asked(engine, false)).toEqual([]);
  });

  it("is looked at fully after its slice has arrived, if a glance is not enough", async () => {
    const { session, engine } = sessionFor(DIM);
    loading(session);
    await wait(50);
    engine.contrasts[0].answer(glimpse(20, 30));
    engine.contrasts[1].answer(glimpse(40, 50));
    await settled();
    loading(session, [0, 900]);
    expect(windowOf(session, 0)).toMatchObject(forNow(20, 30));
    expect(asked(engine, false)).toEqual([]);
    loaded(session);
    loaded(session);
    await settled();
    expect(asked(engine, false)).toEqual([0, 1]);
    engine.contrasts[2].answer(found(22, 33));
    await settled();
    expect(windowOf(session, 0)).toMatchObject(final(22, 33));
    expect(windowOf(session, 1)).toMatchObject(forNow(40, 50));
  });

  it("waits for the full look for a moment, if the glance was over soon", async () => {
    const quick = sessionFor(ONE);
    const slow = sessionFor(ONE);
    const changes = vi.fn();
    quick.session.state.subscribe(changes);
    loaded(quick.session);
    loaded(slow.session);
    await wait(49);
    quick.engine.contrasts[0].answer(glimpse(20, 30));
    slow.engine.contrasts[0].answer(glimpse(20, 30));
    await wait(99);
    quick.engine.contrasts[1].answer(found(22, 33));
    await settled();
    expect(windowOf(slow.session).window).toBeNull();
    await wait(1);
    expect(windowOf(slow.session)).toMatchObject(forNow(20, 30));
    await wait(5000);
    expect(windowOf(quick.session)).toMatchObject(final(22, 33));
    expect(changes).toHaveBeenCalledTimes(1);
  });

  describe("of a stack of which the server has yet to compute the coarser levels", () => {
    const FLAT: FileLike = { ...ONE, levels: 3, computedFrom: 1 };

    it.each([
      ["2D", chooseView("2d")],
      ["Slices", chooseView("slices")],
    ])("is glanced at in the slice on screen in %s, which is there before", (_, choose) => {
      const { session, engine } = sessionFor(FLAT);
      session.apply(choose);
      session.apply(setSlice(2, 7));
      const { viewports, ...rest } = reportOn(session);
      const coarse = viewports.map((one) => ({ ...one, detail: { ...one.detail, level: 1 } }));
      session.onReport({ ...rest, viewports: coarse });
      const sight = { time: 0, level: 0, from: [0, 0, 7], to: [512, 512, 8] };
      expect(engine.contrastsInSight).toMatchObject([{ channel: 0, sight, isGlance: true }]);
      expect(engine.contrasts).toEqual([]);
    });

    it.each([
      ["the volume", chooseView("volume")],
      ["slices across another axis", chooseDirection(0)],
    ])("is glanced at as a whole for %s, which waits for the server anyway", (_, choose) => {
      const { session, engine } = sessionFor(FLAT);
      session.apply(choose);
      loading(session);
      expect(asked(engine, true)).toEqual([0]);
      expect(engine.contrastsInSight).toEqual([]);
    });

    it("is glanced at in a slice across another axis, if the server cuts those as well", () => {
      const { session, engine } = sessionFor({ ...FLAT, isCutAcross: true });
      session.apply(chooseView("2d"));
      session.apply(chooseDirection(0));
      session.apply(setSlice(0, 300));
      loading(session);
      expect(engine.contrastsInSight).toMatchObject([
        { sight: { level: 0, from: [300, 0, 0], to: [301, 512, 40] }, isGlance: true },
      ]);
      expect(engine.contrasts).toEqual([]);
    });

    it("does not wait for the full look, which cannot be over soon", async () => {
      const { session, engine } = sessionFor(FLAT);
      loaded(session);
      engine.contrastsInSight[0].answer(glimpse(20, 30));
      await settled();
      expect(windowOf(session)).toMatchObject(forNow(20, 30));
      engine.contrasts[0].answer(found(22, 33));
      await settled();
      expect(windowOf(session)).toMatchObject(final(22, 33));
    });
  });

  it("is looked at fully after 1 s, even if its slice is still on its way", async () => {
    const { session, engine } = sessionFor(ONE);
    loading(session, [100, 900]);
    await wait(200);
    engine.contrasts[0].answer(glimpse(20, 30));
    await wait(799);
    expect(asked(engine, false)).toEqual([]);
    await wait(1);
    expect(asked(engine, false)).toEqual([0]);
    // What the glance has found is better than what is in sight.
    expect(windowOf(session)).toMatchObject(forNow(20, 30));
    engine.contrasts[1].answer(found(22, 33));
    await settled();
    expect(windowOf(session)).toMatchObject(final(22, 33));
  });

  it("is not looked at any more once somebody has set a window", async () => {
    const { session, engine } = sessionFor(ONE);
    loading(session, [100, 900]);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    engine.contrasts[0].answer(glimpse(20, 30));
    await wait(5000);
    loaded(session);
    await wait(5000);
    expect(engine.contrasts).toHaveLength(1);
    expect(windowOf(session)).toMatchObject(final(5, 6));
  });

  it("keeps the window of the glance if the full look fails", async () => {
    const { session, engine } = sessionFor(ONE);
    loading(session);
    await wait(50);
    engine.contrasts[0].answer(glimpse(20, 30));
    loaded(session);
    await settled();
    engine.contrasts[1].fail(new Error("offline"));
    await settled();
    expect(windowOf(session)).toMatchObject(final(20, 30));
    // It is not what Auto stands for.
    expect(session.windows.findings.get()[0].auto).toBeNull();
  });

  it("keeps it for now if only the server has trouble, and is looked at again", async () => {
    const { session, engine } = sessionFor(ONE);
    loading(session);
    await wait(50);
    engine.contrasts[0].answer(glimpse(20, 30));
    loaded(session);
    await settled();
    engine.contrasts[1].fail(new LensDataError("server", "502"));
    await wait(249);
    expect(windowOf(session)).toMatchObject(forNow(20, 30));
    expect(asked(engine, false)).toEqual([0]);
    await wait(1);
    engine.contrasts[2].answer(found(22, 33));
    await settled();
    expect(windowOf(session)).toMatchObject(final(22, 33));
    expect(session.windows.findings.get()[0].auto).toEqual({ low: 22, high: 33 });
  });

  it("is looked at fully at once if the glance finds no difference", async () => {
    const { session, engine } = sessionFor(ONE);
    loading(session);
    engine.contrasts[0].answer(NONE);
    await settled();
    expect(asked(engine, false)).toEqual([0]);
    engine.contrasts[1].answer(NONE);
    await settled();
    // There may be one in the slice that is on its way.
    expect(windowOf(session).window).toBeNull();
    loaded(session);
    await settled();
    engine.contrasts[2].answer(NONE);
    await settled();
    expect(windowOf(session)).toMatchObject(final(100, 900));
  });

  it("is not given what is in sight of a slice that has not arrived if the look fails", async () => {
    const { session, engine } = sessionFor(ONE);
    loading(session, [200, 300]);
    engine.contrasts[0].fail(new Error("offline"));
    await settled();
    loading(session, [200, 300]);
    await settled();
    expect(asked(engine, false)).toEqual([]);
    expect(windowOf(session).window).toBeNull();
    await wait(1000);
    engine.contrasts[1].fail(new Error("offline"));
    await settled();
    loading(session, [200, 300]);
    expect(windowOf(session)).toMatchObject(forNow(200, 300));
    expect(asked(engine, false)).toEqual([0]);
    loaded(session);
    await settled();
    engine.contrasts[2].fail(new Error("offline"));
    await settled();
    expect(windowOf(session)).toMatchObject(final(100, 900));
  });

  it("is shown from the smallest to the largest value in sight after 1 s, for now", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session);
    await wait(999);
    expect(windowOf(session).window).toBeNull();
    await wait(1);
    const inSight = forNow(100, 900);
    expect(windowOf(session)).toMatchObject(inSight);
    // What is seen later does not change it.
    session.apply(setSlice(2, 3));
    loaded(session, [0, 2000]);
    await wait(5000);
    expect(windowOf(session)).toMatchObject(inSight);
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(windowOf(session)).toMatchObject(final(20, 30));
    session.apply(setSlice(2, 4));
    loaded(session, [0, 3000]);
    await wait(5000);
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
  });

  it("does not change twice if the window is found in time", async () => {
    const { session, engine } = sessionFor(ONE);
    const changes = vi.fn();
    session.state.subscribe(changes);
    loaded(session);
    await wait(500);
    engine.contrasts[0].answer(found(20, 30));
    await wait(5000);
    expect(changes).toHaveBeenCalledTimes(1);
  });

  it("keeps what somebody has set before its window is found", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    engine.contrasts[0].answer(found(20, 30));
    await wait(5000);
    expect(windowOf(session).window).toEqual({ low: 5, high: 6 });
  });

  it("gets the range in sight if the look fails", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session);
    engine.contrasts[0].fail(new Error("damaged"));
    await settled();
    engine.contrasts[1].fail(new Error("damaged"));
    await settled();
    expect(windowOf(session)).toMatchObject(final(100, 900));
  });

  it("waits while nothing of it has arrived, and is looked at once something has", async () => {
    const { session, engine } = sessionFor(ONE);
    failed(session);
    engine.contrasts[0].fail(new Error("not allowed"));
    failed(session);
    await wait(5000);
    expect(engine.contrasts).toHaveLength(1);
    expect(windowOf(session).window).toBeNull();
    // The session is back.
    loaded(session);
    await settled();
    engine.contrasts[1].answer(found(20, 30));
    await settled();
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
  });

  it("is looked at again if neither the look nor the slice says anything", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session, null);
    engine.contrasts[0].fail(new Error("offline"));
    await settled();
    engine.contrasts[1].fail(new Error("offline"));
    await settled();
    expect(windowOf(session).window).toBeNull();
    session.apply(setSlice(2, 3));
    loaded(session, null);
    await settled();
    expect(engine.contrasts).toHaveLength(3);
    engine.contrasts[2].answer(found(20, 30));
    await settled();
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
  });

  it("gets the whole range of its type if there is no difference in its samples", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session, [7, 7]);
    engine.contrasts[0].answer(NONE);
    await settled();
    engine.contrasts[1].answer(NONE);
    await settled();
    expect(windowOf(session)).toMatchObject({ window: WHOLE, isProvisional: false });
    // That is what Auto stands for then.
    expect(session.windows.findings.get()[0].auto).toEqual(WHOLE);
  });

  describe("and in which the look has found no difference", () => {
    /** A large mask, of which only the empty ground has been seen. */
    const openMask = async () => {
      const all = sessionFor(ONE);
      loaded(all.session, [0, 0]);
      for (const question of [0, 1]) {
        all.engine.contrasts[question].answer(NONE);
        await settled();
      }
      expect(windowOf(all.session)).toMatchObject(final(0, 65_535));
      return all;
    };
    const autoOf = (session: LensSession) => session.windows.findings.get()[0].auto;

    it("gets the range in sight once there is one in it", async () => {
      const { session, engine } = await openMask();
      loaded(session, [0, 0]);
      expect(windowOf(session)).toMatchObject(final(0, 65_535));
      // The rest of the slice may have more.
      loading(session, [0, 1]);
      expect(windowOf(session)).toMatchObject(final(0, 65_535));
      loaded(session, [0, 2]);
      expect(windowOf(session)).toMatchObject(final(0, 2));
      expect(autoOf(session)).toEqual({ low: 0, high: 2 });
      expect(engine.contrasts).toHaveLength(2);
    });

    it("gets more once there is more in sight, and never less", async () => {
      const { session } = await openMask();
      loaded(session, [0, 2]);
      // One slice says nothing about how bright the others are.
      loaded(session, [0, 9]);
      expect(windowOf(session)).toMatchObject(final(0, 9));
      loaded(session, [3, 4]);
      loaded(session, [0, 0]);
      expect(windowOf(session)).toMatchObject(final(0, 9));
      expect(autoOf(session)).toEqual({ low: 0, high: 9 });
    });

    it("gets it also if nothing but one cell is in sight then", async () => {
      const { session } = await openMask();
      loaded(session, [1, 1]);
      expect(windowOf(session)).toMatchObject(final(0, 1));
    });

    it("gets it also if the file was left in between", async () => {
      const { session } = await openMask();
      const { state, findings } = session.keep();
      const again = sessionFor(ONE, state, findings);
      loaded(again.session, [0, 1]);
      expect(windowOf(again.session)).toMatchObject(final(0, 1));
      const kept = again.session.keep();
      const last = sessionFor(ONE, kept.state, kept.findings);
      loaded(last.session, [0, 9]);
      expect(windowOf(last.session)).toMatchObject(final(0, 9));
    });

    it("keeps what somebody has set, and Auto stands for the range in sight", async () => {
      const { session, engine } = await openMask();
      session.apply(setWindow(0, { low: 0, high: 100 }));
      loaded(session, [0, 1]);
      expect(windowOf(session)).toMatchObject(final(0, 100));
      void session.windows.setAuto(0);
      expect(windowOf(session)).toMatchObject(final(0, 1));
      expect(engine.contrasts).toHaveLength(2);
      // Whoever has asked for Auto has not set a window.
      loaded(session, [0, 9]);
      expect(windowOf(session)).toMatchObject(final(0, 9));
    });

    it("keeps it also if somebody has set the same values", async () => {
      const { session } = await openMask();
      session.apply(setWindow(0, { low: 0, high: 65_535 }));
      loaded(session, [0, 1]);
      expect(windowOf(session)).toMatchObject(final(0, 65_535));
    });

    it("keeps it also if it is Full, which is the range in sight at that moment", async () => {
      const { session } = await openMask();
      loaded(session, [0, 2]);
      const { seen } = session.windows.findings.get()[0];
      session.apply(setWindow(0, seen as DisplayWindow));
      loaded(session, [0, 9]);
      expect(windowOf(session)).toMatchObject(final(0, 2));
      expect(autoOf(session)).toEqual({ low: 0, high: 9 });
    });
  });

  it("gets the range in sight if only the look has found no difference", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session, [0, 9]);
    engine.contrasts[0].answer(NONE);
    await settled();
    engine.contrasts[1].answer(NONE);
    await settled();
    expect(windowOf(session).window).toEqual({ low: 0, high: 9 });
  });

  it("is also looked at where the file has no data", async () => {
    const { session, engine } = sessionFor(ONE);
    report(session, { absent: 4, range: null });
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
  });

  it("is left alone by a report from before it was switched on or off", async () => {
    const { session, engine } = sessionFor(DIM);
    const both = reportOn(session);
    session.apply(toggleChannel(1));
    session.onReport(both);
    expect(engine.contrasts.map(({ channel }) => channel)).toEqual([0]);
    const single = reportOn(session);
    session.apply(toggleChannel(1));
    session.onReport(single);
    expect(engine.contrasts).toHaveLength(1);
    session.onReport(reportOn(session));
    expect(engine.contrasts.map(({ channel }) => channel)).toEqual([0, 1]);
  });

  it("gets its window also if it was switched off while it was looked at", async () => {
    const { session, engine } = sessionFor(DIM);
    loaded(session);
    session.apply(toggleChannel(1));
    engine.contrasts[1].answer(found(20, 30));
    await settled();
    session.apply(toggleChannel(1));
    expect(windowOf(session, 1).window).toEqual({ low: 20, high: 30 });
  });

  it("has to be there in every tile before it is looked at fully", async () => {
    const { session, engine } = sessionFor(ONE, { view: "slices" });
    const whole = reportOn(session);
    const [first, ...others] = whole.viewports;
    const channels = first.channels.map((channel) => ({ ...channel, pending: 1, covered: false }));
    session.onReport({ ...whole, viewports: [{ ...first, channels }, ...others] });
    engine.contrasts[0].answer(glimpse(20, 30));
    await settled();
    expect(asked(engine, false)).toEqual([]);
    session.onReport(whole);
    await settled();
    expect(asked(engine, false)).toEqual([0]);
  });
});

describe("nothing is looked for", () => {
  it("if the file has a window, and cannot hold labels", async () => {
    const window = { low: 1, high: 2 };
    const { session, engine } = sessionFor({ ...DIM, channels: [{ window }, { window }] });
    loaded(session);
    await wait(5000);
    expect(engine.contrasts).toEqual([]);
    expect(windowOf(session).window).toEqual(window);
  });

  it.each([
    ["labels", ORGANS],
    ["photos", PHOTO],
  ])("in %s, which have no contrast", async (_, like) => {
    const { session, engine } = sessionFor(like);
    session.apply(setLook(0, { window: null }));
    const before = session.state.get();
    session.windows.wantLine(true);
    loaded(session);
    await wait(5000);
    expect(engine.contrasts).toEqual([]);
    expect(engine.measures).toEqual([]);
    expect(session.state.get()).toBe(before);
  });
});

describe("whether the samples look like labels", () => {
  const LIKE = { looksLikeLabels: true };
  const MASK: FileLike = { ...ONE, channels: [{ window: { low: 0, high: 9 } }] };
  const answerOf = ({ windows }: LensSession) => windows.findings.get()[0].looksLikeLabels;
  /** Opens a file that is there as a whole, and says what the next glance has seen. */
  const glanceAt = async (like: FileLike, contrast: Contrast) => {
    const { session, engine } = sessionFor(like);
    loaded(session);
    engine.contrasts[0].answer(contrast);
    await settled();
    return { session, engine };
  };

  it("says the look for a window, once that is over", async () => {
    const { session, engine } = await glanceAt(ONE, { ...glimpse(0, 9), ...LIKE });
    expect(answerOf(session)).toBeNull();
    expect(asked(engine, false)).toEqual([0]);
    engine.contrasts[1].answer({ ...found(0, 9), ...LIKE });
    await settled();
    expect(answerOf(session)).toBe(true);
    expect(engine.contrasts).toHaveLength(2);
    // A glance may be all it takes.
    const quick = sessionFor(ONE);
    loading(quick.session);
    quick.engine.contrasts[0].answer({ ...found(0, 9), ...LIKE });
    await settled();
    expect(answerOf(quick.session)).toBe(true);
    loaded(quick.session);
    expect(quick.engine.contrasts).toHaveLength(1);
  });

  it("is asked where the file has a window, but not before the picture is there", async () => {
    const { session, engine } = sessionFor(MASK);
    loading(session, [0, 9]);
    await settled();
    expect(engine.contrasts).toEqual([]);
    loaded(session, [0, 9]);
    loaded(session, [0, 9]);
    expect(asked(engine, true)).toEqual([0]);
    engine.contrasts[0].answer({ ...glimpse(1, 2), ...LIKE });
    await settled();
    expect(answerOf(session)).toBe(true);
    expect(engine.contrasts).toHaveLength(1);
    // Nobody has asked for a window.
    expect(session.windows.findings.get()[0].auto).toBeNull();
    expect(windowOf(session)).toMatchObject(final(0, 9));
  });

  it.each([
    ["leaves it open", { ...glimpse(0, 9), looksLikeLabels: null }],
    ["finds no difference", NONE],
  ])("is asked in full if a glance %s", async (_, contrast) => {
    const { session, engine } = await glanceAt(MASK, contrast);
    expect(answerOf(session)).toBeNull();
    expect(asked(engine, false)).toEqual([0]);
    engine.contrasts[1].answer({ ...found(0, 9), ...LIKE });
    await settled();
    expect(answerOf(session)).toBe(true);
  });

  it("is no if there is no difference anywhere, and unknown if nobody can tell", async () => {
    const { session, engine } = await glanceAt(MASK, NONE);
    engine.contrasts[1].answer(NONE);
    await settled();
    expect(answerOf(session)).toBe(false);
    const other = sessionFor(MASK);
    loaded(other.session);
    other.engine.contrasts[0].fail(new Error("too large"));
    await settled();
    expect(answerOf(other.session)).toBeNull();
    expect(other.engine.contrasts).toHaveLength(1);
  });

  it("is not asked where there are numbers below zero, as in CT", () => {
    const { session, engine } = sessionFor({ ...MASK, dataType: "int16" });
    loaded(session, [-1, 9]);
    expect(engine.contrasts).toEqual([]);
  });

  it("is not asked if somebody has chosen a look, or it is known from the last time", () => {
    const { session, engine } = sessionFor(MASK);
    session.apply(setLook(0, { gamma: 2 }));
    loaded(session);
    expect(engine.contrasts).toEqual([]);
    const again = sessionFor(MASK, {}, [{ ...NOTHING_FOUND, looksLikeLabels: false }]);
    loaded(again.session);
    expect(again.engine.contrasts).toEqual([]);
  });
});

describe("the colours of a picture that is not a photo", () => {
  const windows = (session: LensSession) =>
    session.state.get().channels.map(({ window }) => window);
  const threeOf = (low: number, high: number) => Array(3).fill({ low, high }) as DisplayWindow[];

  it.each([
    ["with more than 8 bits", DEEP_PHOTO],
    ["in a stack", COLOR_STACK],
    ["in a series", { ...PHOTO, times: 5 }],
  ])("share the window that holds what was found for each of them: %s", async (_, like) => {
    const { session, engine } = sessionFor(like);
    loaded(session);
    expect(engine.contrasts.map(({ channel }) => channel)).toEqual([0, 1, 2]);
    engine.contrasts[2].answer(found(0, 500, { low: 3, high: 1800 }));
    engine.contrasts[1].answer(found(0, 900, { low: 5, high: 950 }));
    await settled();
    expect(windows(session)).toEqual([null, null, null]);
    // There is no red anywhere.
    engine.contrasts[0].answer(NONE);
    await settled();
    expect(windows(session)).toEqual(threeOf(0, 900));
    expect(windowOf(session).isProvisional).toBe(false);
    expect(session.windows.findings.get()[0].seen).toEqual({ low: 0, high: 1800 });
  });

  it("are looked at fully if a glance at one of them is not enough", async () => {
    const { session, engine } = sessionFor(DEEP_PHOTO);
    loading(session);
    await wait(50);
    engine.contrasts[0].answer(found(0, 900));
    engine.contrasts[1].answer(glimpse(0, 700));
    engine.contrasts[2].answer(found(0, 500));
    await settled();
    expect(windows(session)).toEqual(threeOf(0, 900));
    expect(windowOf(session).isProvisional).toBe(true);
    loaded(session);
    await settled();
    expect(asked(engine, false)).toEqual([0, 1, 2]);
  });

  it("are shown from black to the brightest in sight after 1 s, for now", async () => {
    const { session } = sessionFor(DEEP_PHOTO);
    const whole = reportOn(session);
    const ranges: Vec2[] = [
      [100, 200],
      [300, 400],
      [500, 900],
    ];
    const [viewport] = whole.viewports;
    const channels = viewport.channels.map((color, n) => ({ ...color, range: ranges[n] }));
    session.onReport({ ...whole, viewports: [{ ...viewport, channels }] });
    await wait(1000);
    expect(windows(session)).toEqual(threeOf(0, 900));
    expect(session.windows.findings.get()[0].seen).toEqual({ low: 0, high: 900 });
  });

  it("are counted together", async () => {
    const { session, engine } = sessionFor(DEEP_PHOTO);
    session.windows.wantLine(true);
    loaded(session);
    session.apply(setWindow(0, { low: 0, high: 500 }));
    expect(engine.measures.map(({ channel }) => channel)).toEqual([0, 1, 2]);
    const line = { low: 0, high: 750 };
    engine.measures[0].answer({ ...line, counts: [1, 2, 3] });
    engine.measures[1].answer({ ...line, counts: [10, 20, 30] });
    engine.measures[2].answer({ ...line, counts: [100, 200, 300] });
    await settled();
    expect(session.windows.line.get()).toEqual({ channel: 0, range: line, counts: [111, 222, 333] });
  });
});

describe("a scan that is surely CT", () => {
  it("opens with the window for the brain as soon as that is seen", async () => {
    const { session, engine } = sessionFor(SCAN);
    loading(session, [-1000, 1800]);
    expect(windowOf(session)).toMatchObject(final(0, 80));
    loaded(session, [-1024, 1800]);
    await wait(5000);
    expect(engine.contrasts).toEqual([]);
    expect(windowOf(session).window).toEqual({ low: 0, high: 80 });
  });

  it("opens with it also if only the look has shown that", async () => {
    const { session, engine } = sessionFor(SCAN);
    loaded(session, [-1000, 200]);
    engine.contrasts[0].answer(found(-900, 300, { low: -1024, high: 2000 }));
    await settled();
    expect(windowOf(session).window).toEqual({ low: 0, high: 80 });
  });

  describe("although it was resampled to broken numbers", () => {
    const RESAMPLED: FileLike = { ...SCAN, dataType: "float32" };
    const range = { low: -1023.8, high: 3071 };

    it("opens with it once the window shows how much air there is", async () => {
      const { session, engine } = sessionFor(RESAMPLED);
      loading(session, [-1023.8, 1800]);
      await wait(50);
      expect(windowOf(session).window).toBeNull();
      engine.contrasts[0].answer(glimpse(-1010.5, 1200, range));
      await settled();
      expect(windowOf(session)).toMatchObject(final(0, 80));
    });

    it("does not if that begins elsewhere, as in functional MR", async () => {
      const { session, engine } = sessionFor(RESAMPLED);
      loaded(session, [-1023.8, 1800]);
      // For a while there is only the range of what is in sight, which says nothing about CT.
      await wait(1000);
      expect(windowOf(session)).toMatchObject(forNow(-1023.8, 1800));
      engine.contrasts[0].answer(found(-12.5, 1200, range));
      await settled();
      expect(windowOf(session)).toMatchObject(final(-12.5, 1200));
    });
  });

  it("keeps the window that somebody has set", () => {
    const { session } = sessionFor(SCAN);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    loaded(session, [-1000, 1800]);
    expect(windowOf(session).window).toEqual({ low: 5, high: 6 });
  });
});

describe("Auto", () => {
  it("sets the window that is known at once", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session);
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    session.apply(setWindow(0, { low: 5, high: 6 }));
    void session.windows.setAuto(0);
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
    expect(engine.contrasts).toHaveLength(1);
  });

  it("looks at the samples if the window came from the file, and says so", async () => {
    const { session, engine } = sessionFor({ ...ONE, channels: [{ window: { low: 1, high: 2 } }] });
    void session.windows.setAuto(0);
    void session.windows.setAuto(0);
    expect(searched(session)).toEqual(["Auto"]);
    expect(engine.contrasts).toHaveLength(1);
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(searched(session)).toEqual([]);
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
  });

  it("gives way to what somebody has set in the meantime", async () => {
    const { session, engine } = sessionFor({ ...ONE, channels: [{ window: { low: 1, high: 2 } }] });
    void session.windows.setAuto(0);
    session.apply(setLook(0, { gamma: 2 }));
    expect(searched(session)).toEqual(["Auto"]);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    expect(searched(session)).toEqual([]);
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(windowOf(session)).toMatchObject({ window: { low: 5, high: 6 }, gamma: 2 });
  });

  it("can be asked for again after that, before it has been found", async () => {
    const { session, engine } = sessionFor({ ...ONE, channels: [{ window: { low: 1, high: 2 } }] });
    void session.windows.setAuto(0);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    void session.windows.setAuto(0);
    expect(searched(session)).toEqual(["Auto"]);
    expect(engine.contrasts).toHaveLength(1);
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(searched(session)).toEqual([]);
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
  });

  it("asks for nothing that is on its way already", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session);
    void session.windows.setAuto(0);
    expect(engine.contrasts).toHaveLength(1);
    expect(searched(session)).toEqual(["Auto"]);
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(searched(session)).toEqual([]);
    expect(windowOf(session).window).toEqual({ low: 20, high: 30 });
  });

  it("can be asked for before the channel has any window", async () => {
    const { session, engine } = sessionFor(ONE);
    void session.windows.setAuto(0);
    loading(session, [100, 900]);
    // Meanwhile it is shown as it can be.
    await wait(500);
    engine.contrasts[1].answer(glimpse(40, 50));
    await settled();
    expect(windowOf(session)).toMatchObject(forNow(40, 50));
    await wait(1000);
    expect(asked(engine, false)).toEqual([0]);
    expect(searched(session)).toEqual(["Auto"]);
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(windowOf(session)).toMatchObject(final(20, 30));
  });

  it("gives way to nothing that is found, also if a scan turns out to be CT", async () => {
    const answer = found(-900, 300, { low: -1024, high: 2000 });
    const onScreen = sessionFor(SCAN);
    void onScreen.session.windows.setAuto(0);
    loaded(onScreen.session, [-1024, 1800]);
    onScreen.engine.contrasts[0].answer(answer);

    const inTheSamples = sessionFor(SCAN);
    loaded(inTheSamples.session, [-1000, 200]);
    void inTheSamples.session.windows.setAuto(0);
    inTheSamples.engine.contrasts[0].answer(answer);

    await settled();
    expect(windowOf(onScreen.session).window).toEqual({ low: -900, high: 300 });
    expect(windowOf(inTheSamples.session).window).toEqual({ low: -900, high: 300 });
  });

  it("does something also where there is no difference in the samples", async () => {
    const { session, engine } = sessionFor({ ...ONE, channels: [{ window: { low: 1, high: 2 } }] });
    loaded(session, [7, 7]);
    void session.windows.setAuto(0);
    engine.contrasts[0].answer(NONE);
    await settled();
    expect(windowOf(session).window).toEqual(WHOLE);
  });

  it("leaves a channel without a window the range in sight if the look fails", async () => {
    const { session, engine } = sessionFor(ONE);
    void session.windows.setAuto(0);
    loaded(session);
    for (const { fail } of engine.contrasts) fail(new Error("offline"));
    await settled();
    expect(windowOf(session)).toMatchObject(final(100, 900));
  });

  it("changes nothing else if the look fails, and looks again the next time", async () => {
    const { session, engine } = sessionFor({ ...ONE, channels: [{ window: { low: 1, high: 2 } }] });
    void session.windows.setAuto(0);
    engine.contrasts[0].fail(new Error("offline"));
    await settled();
    expect(windowOf(session).window).toEqual({ low: 1, high: 2 });
    expect(searched(session)).toEqual([]);
    void session.windows.setAuto(0);
    expect(engine.contrasts).toHaveLength(2);
  });
});

describe("In view", () => {
  const SET: FileLike = { ...ONE, channels: [{ window: { low: 1, high: 2 } }] };
  const WHOLE_SLICE = { time: 0, level: 0, from: [0, 0, 20], to: [512, 512, 21] };
  const answered = async (engine: RecordingEngine, ...answers: Contrast[]) => {
    for (const [n, { answer }] of engine.contrastsInSight.entries()) {
      answer(answers[n] ?? answers[0]);
    }
    await settled();
  };

  it("sets the window that the samples on screen give", async () => {
    const { session, engine } = sessionFor(SET);
    loaded(session);
    void session.windows.setInView(0);
    expect(searched(session)).toEqual(["In view"]);
    expect(engine.contrastsInSight).toMatchObject([{ channel: 0, sight: WHOLE_SLICE }]);
    await answered(engine, found(20, 30));
    expect(searched(session)).toEqual([]);
    expect(windowOf(session)).toMatchObject(final(20, 30));
    const window = { low: 20, high: 30 };
    expect(session.windows.inView.get()).toMatchObject([{ channel: 0, window }]);
  });

  it("looks at nothing before anything is on screen", () => {
    const { session, engine } = sessionFor(SET);
    void session.windows.setInView(0);
    expect(searched(session)).toEqual([]);
    expect(engine.contrastsInSight).toEqual([]);
  });

  it("does not follow another slice, but can be asked for again there", async () => {
    const { session, engine } = sessionFor(SET);
    loaded(session);
    void session.windows.setInView(0);
    await answered(engine, found(20, 30));
    loaded(session);
    expect(session.windows.inView.get()).toHaveLength(1);
    session.apply(setSlice(2, 21));
    loaded(session);
    expect(session.windows.inView.get()).toEqual([]);
    expect(windowOf(session)).toMatchObject(final(20, 30));
    void session.windows.setInView(0);
    expect(engine.contrastsInSight.map(({ sight }) => sight.from[2])).toEqual([20, 21]);
  });

  it("is what was asked for, also if another slice comes before the answer", async () => {
    const { session, engine } = sessionFor(SET);
    loaded(session);
    void session.windows.setInView(0);
    session.apply(setSlice(2, 21));
    loaded(session);
    await answered(engine, found(20, 30));
    expect(windowOf(session)).toMatchObject(final(20, 30));
    expect(session.windows.inView.get()).toEqual([]);
  });

  it("stays the same while finer samples of the same place arrive", async () => {
    const { session, engine } = sessionFor(SET);
    loaded(session);
    void session.windows.setInView(0);
    await answered(engine, found(20, 30));
    const whole = reportOn(session);
    const [viewport] = whole.viewports;
    const detail = { ...viewport.detail, level: 1 };
    session.onReport({ ...whole, viewports: [{ ...viewport, detail }] });
    expect(session.windows.inView.get()).toHaveLength(1);
  });

  it("holds what is seen in all three slices, and in all three colours", async () => {
    const slices = sessionFor(SET, { view: "slices" });
    loaded(slices.session);
    void slices.session.windows.setInView(0);
    // The volume beside them holds everything, and does not count.
    const asked = slices.engine.contrastsInSight;
    expect(asked.map(({ sight }) => sight.from)).toEqual([
      [0, 0, 20],
      [0, 256, 0],
      [256, 0, 0],
    ]);
    [found(20, 30), found(5, 25), NONE].forEach((one, n) => asked[n].answer(one));
    await settled();
    expect(windowOf(slices.session).window).toEqual({ low: 5, high: 30 });

    const channels = Array(3).fill({ window: { low: 0, high: 9 } });
    const picture = sessionFor({ ...COLOR_STACK, channels });
    loaded(picture.session);
    void picture.session.windows.setInView(0);
    expect(picture.engine.contrastsInSight.map(({ channel }) => channel)).toEqual([0, 1, 2]);
    await answered(picture.engine, found(0, 30), found(0, 50), found(0, 40));
    expect([0, 1, 2].map((color) => windowOf(picture.session, color).window?.high)).toEqual([
      50, 50, 50,
    ]);
  });

  it("is what the cutaway has left of a volume, however that is turned", async () => {
    const { session, engine } = sessionFor(SET, { view: "volume" });
    session.apply(setCut(2, [5, 9]));
    loaded(session);
    void session.windows.setInView(0);
    const [{ sight }] = engine.contrastsInSight;
    expect([sight.from, sight.to]).toEqual([[0, 0, 5], [512, 512, 10]]);
    await answered(engine, found(20, 30));
    loaded(session);
    expect(session.windows.inView.get()).toHaveLength(1);
    session.apply(setCut(2, [5, 8]));
    loaded(session);
    expect(session.windows.inView.get()).toEqual([]);
  });

  it("changes nothing if there is no difference, or if the look fails", async () => {
    const { session, engine } = sessionFor(SET);
    loaded(session);
    void session.windows.setInView(0);
    await answered(engine, NONE);
    void session.windows.setInView(0);
    engine.contrastsInSight[1].fail(new Error("too large"));
    await settled();
    expect(windowOf(session)).toMatchObject(final(1, 2));
    expect([searched(session), session.windows.inView.get()]).toEqual([[], []]);
  });

  it("gives way to what somebody has chosen in the meantime, and so does Auto to it", async () => {
    const { session, engine } = sessionFor(SET);
    loaded(session);
    void session.windows.setInView(0);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    expect(searched(session)).toEqual([]);
    await answered(engine, found(20, 30));
    expect(windowOf(session)).toMatchObject(final(5, 6));

    void session.windows.setAuto(0);
    void session.windows.setInView(0);
    expect(searched(session)).toEqual(["In view"]);
    engine.contrastsInSight[1].answer(found(40, 50));
    engine.contrasts[0].answer(found(60, 70));
    await settled();
    expect(windowOf(session)).toMatchObject(final(40, 50));
    expect(session.windows.inView.get()).toMatchObject([{ window: { low: 40, high: 50 } }]);
  });

  it("comes also if the window of a new file is found, or gets better, before that", async () => {
    const { session, engine } = sessionFor(ONE);
    loaded(session);
    void session.windows.setInView(0);
    await wait(50);
    engine.contrasts[0].answer(glimpse(40, 50));
    await settled();
    engine.contrasts[1].answer(found(60, 70));
    await settled();
    expect(windowOf(session)).toMatchObject(final(60, 70));
    expect(searched(session)).toEqual(["In view"]);
    await answered(engine, found(20, 30));
    expect(windowOf(session)).toMatchObject(final(20, 30));
  });
});

it("shows a video as it was made, and looks for another contrast only if somebody asks", async () => {
  const { session, engine } = sessionFor(FILM);
  loading(session, [0, 90]);
  loaded(session, [0, 90]);
  await wait(3000);
  expect(windowOf(session).window).toEqual({ low: 0, high: 255 });
  expect(engine.contrasts).toEqual([]);
  void session.windows.setAuto(0);
  expect(engine.contrasts.length).toBeGreaterThan(0);
});

describe("the line of the histogram", () => {
  const WINDOW = { low: 100, high: 300 };
  const setUp = (like: FileLike = { ...ONE, channels: [{ window: WINDOW }] }) => {
    const all = sessionFor(like);
    all.session.windows.wantLine(true);
    return { ...all, windows: all.session.windows };
  };

  it("is counted once the first picture is there, if somebody looks at it", async () => {
    const { session, engine, windows } = setUp();
    loading(session, [0, 1000]);
    expect(windows.line.get()).toBeNull();
    loaded(session, [0, 1000]);
    expect(engine.measures).toHaveLength(1);
    expect(windows.line.get()).toEqual({ channel: 0, range: { low: 0, high: 400 }, counts: null });
    engine.measures[0].answer({ low: 0, high: 400, counts: [1, 2, 3] });
    await settled();
    expect(windows.line.get()?.counts).toEqual([1, 2, 3]);
  });

  it("is not counted while nobody looks at it", () => {
    const { session, engine } = sessionFor({ ...ONE, channels: [{ window: WINDOW }] });
    loaded(session);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    expect(engine.measures).toEqual([]);
    session.windows.wantLine(true);
    expect(engine.measures).toHaveLength(1);
    session.windows.wantLine(false);
    session.apply(setWindow(0, { low: 7, high: 8 }));
    expect(engine.measures).toHaveLength(1);
  });

  it("does not change with the slice or the view", async () => {
    const { session, engine } = setUp();
    loaded(session, [0, 1000]);
    session.apply(setSlice(2, 3));
    loaded(session, [0, 5000]);
    session.apply(chooseView("slices"));
    loaded(session, [0, 9000]);
    expect(engine.measures).toHaveLength(1);
  });

  it("stays as it is while a handle is held, also if a window is found meanwhile", async () => {
    const channels = [{ window: WINDOW }, {}];
    const { session, engine, windows } = setUp({ ...DIM, channels });
    loaded(session, [0, 1000]);
    engine.measures[0].answer({ low: 0, high: 400, counts: [1] });
    await settled();
    const before = windows.line.get();
    windows.hold();
    session.apply(setWindow(0, { low: 100, high: 250 }));
    session.apply(setWindow(0, { low: 100, high: 200 }));
    engine.contrasts[0].answer(found(20, 30));
    await wait(1000);
    expect(windowOf(session, 1).window).toEqual({ low: 20, high: 30 });
    expect(windows.line.get()).toBe(before);
    expect(engine.measures).toHaveLength(1);
    windows.letGo();
    expect(engine.measures).toHaveLength(2);
    expect(engine.measures[1].range).toEqual({ low: 50, high: 250 });
  });

  it("is counted for the newest window only", async () => {
    const { session, engine, windows } = setUp();
    loaded(session, [0, 1000]);
    // What both need goes on loading.
    const measure = vi.spyOn(engine, "measure").mockImplementationOnce((...question) => {
      expect(engine.measures[0].signal?.aborted).toBe(false);
      return engine.measure(...question);
    });
    for (const high of [310, 320, 330]) session.apply(setWindow(0, { low: 100, high }));
    expect(measure).toHaveBeenCalled();
    expect(engine.measures.map(({ signal }) => signal?.aborted)).toEqual([true, true, true, false]);
    engine.measures[1].answer({ low: 0, high: 400, counts: [9] });
    engine.measures[3].answer({ low: 0, high: 445, counts: [3] });
    await settled();
    expect(windows.line.get()).toEqual({ channel: 0, range: { low: 0, high: 445 }, counts: [3] });
  });

  it("belongs to the channel whose contrast is set", async () => {
    const { session, engine, windows } = setUp({
      ...DIM,
      channels: [{ window: WINDOW }, { window: WINDOW }],
    });
    loaded(session, [0, 1000]);
    session.apply(chooseActive(1));
    expect(windows.line.get()?.channel).toBe(1);
    engine.measures[0].answer({ low: 0, high: 400, counts: [9] });
    await settled();
    expect(windows.line.get()?.counts).toBeNull();
  });

  it("is not there before the window of its channel is known", async () => {
    const { session, engine, windows } = setUp(ONE);
    loaded(session);
    await wait(1000);
    expect(windowOf(session).isProvisional).toBe(true);
    expect(windows.line.get()).toBeNull();
    engine.contrasts[0].answer(found(20, 30));
    await settled();
    expect(windows.line.get()?.channel).toBe(0);
  });

  it("of a video is counted only while nothing plays, because it has one decoder", async () => {
    const { session, engine, windows } = setUp(FILM);
    loaded(session, [0, 200]);
    // One for each colour.
    expect(engine.measures).toHaveLength(3);
    session.player.play("time");
    expect(engine.measures.every(({ signal }) => signal?.aborted)).toBe(true);
    session.apply(setWindow(0, { low: 0, high: 100 }));
    await settled();
    expect(engine.measures).toHaveLength(3);
    session.player.pause();
    expect(engine.measures).toHaveLength(6);
    for (const measure of engine.measures.slice(3)) {
      measure.answer({ low: 0, high: 150, counts: [1, 2] });
    }
    await settled();
    expect(windows.line.get()?.counts).toEqual([3, 6]);
    // What has been counted stays.
    session.player.play("time");
    session.player.pause();
    expect(engine.measures).toHaveLength(6);
  });

  it("has no bars if they cannot be counted", async () => {
    const { session, engine, windows } = setUp();
    loaded(session, [0, 1000]);
    engine.measures[0].fail(new Error("offline"));
    await settled();
    expect(windows.line.get()).toMatchObject({ range: { low: 0, high: 400 }, counts: null });
  });

  it("is counted again if the server had trouble", async () => {
    const { session, engine, windows } = setUp();
    loaded(session, [0, 1000]);
    engine.measures[0].fail(new LensDataError("server", "502"));
    await wait(250);
    engine.measures[1].answer({ low: 0, high: 400, counts: [1, 2, 3] });
    await settled();
    expect(windows.line.get()?.counts).toEqual([1, 2, 3]);
  });

  it("is counted again when somebody tries again, and until then it is said why not", async () => {
    const { session, engine, windows } = setUp();
    loaded(session, [0, 1000]);
    engine.measures[0].fail(new LensDataError("signed-out", "401"));
    await settled();
    const said = () => session.notices.notice.get()?.text ?? null;
    expect(said()).toBe("Your session has ended");
    session.retry();
    expect(said()).toBe("Your session has ended");
    const [, ...again] = engine.measures;
    for (const { answer } of again) answer({ low: 0, high: 400, counts: [1, 2, 3] });
    await settled();
    expect(said()).toBeNull();
    expect(windows.line.get()?.counts).toEqual([1, 2, 3]);
    session.retry();
    expect(engine.measures).toHaveLength(1 + again.length);
  });

  it("is not counted before anything of the file has arrived", () => {
    const { session, engine } = setUp();
    failed(session);
    expect(engine.measures).toEqual([]);
    loaded(session);
    expect(engine.measures).toHaveLength(1);
  });
});

it("ends everything with the file", async () => {
  const { session, engine } = sessionFor(DIM);
  session.windows.wantLine(true);
  loaded(session);
  engine.contrasts[0].answer(found(20, 30));
  await settled();
  void session.windows.setAuto(1);
  session.windows.hold();
  session.apply(setWindow(0, { low: 20, high: 90 }));
  session.close();
  expect(vi.getTimerCount()).toBe(0);
  // The panel lets go of the line when it has gone. By then the engine has another file.
  session.windows.letGo();
  const signals = [...engine.contrasts, ...engine.measures].map(({ signal }) => signal);
  expect(signals.every((signal) => signal?.aborted)).toBe(true);
  expect(engine.measures).toHaveLength(1);
  const before = session.state.get();
  // The engine may answer all the same.
  engine.contrasts[1].answer(found(40, 50));
  await wait(5000);
  expect(session.state.get()).toBe(before);
  expect(vi.getTimerCount()).toBe(0);
});
