import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LensDataError } from "../engine/client";
import type { Contrast, Failure, Vec2, Vec3 } from "../engine/protocol";
import { middleOf } from "../model/layout";
import {
  chooseDirection,
  chooseView,
  dropPoint,
  putPoint,
  setDrawing,
  setSlice,
  setSpeed,
  setTime,
  toggleChannel,
} from "../model/state";
import {
  CELLS,
  contrastLike,
  FILM,
  fileLike,
  ORGANS,
  PHOTO,
  RecordingEngine,
  reportOn,
  SCAN,
  sessionFor,
  SURFACE,
  type FileLike,
} from "../testing";
import { firstState } from "../model/first";
import { isAlike } from "../store";
import { LensSession, type KeptCamera } from "./session";

const nextFrame = () => vi.advanceTimersByTime(20);
const kinds = ({ told }: RecordingEngine) => told.map((one) => Object.keys(one)[0]);

/** Close to one corner of the slices. */
const CLOSE: KeptCamera = {
  camera: { kind: "plane", normal: "z", center: [100, 100, 0], scale: 0.125 },
  fitted: false,
};

/** A session whose stage has no size yet. */
const withoutStage = (like: FileLike, cameras: KeptCamera[] = []) => {
  const file = fileLike(like);
  const engine = new RecordingEngine();
  const state = firstState(file);
  const convention = "neurological";
  const session = new LensSession(file, engine, { state, cameras, isNew: true, convention });
  return { session, engine };
};

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("the engine is told", () => {
  it("the stage first, then the view, then the gestures", () => {
    const { session, engine } = withoutStage(CELLS, [CLOSE]);
    session.gesture(2, { kind: "zoom", factor: 2, x: 10, y: 10 });
    session.apply(setSlice(2, 7));
    session.setSurface(SURFACE);
    expect(kinds(engine)).toEqual(["stage", "view", "viewport", "viewport"]);
    expect(engine.told[2]).toEqual({ viewport: 0, gesture: { kind: "place", ...CLOSE } });
  });

  it("everything at once when a file opens, because it shows nothing before", () => {
    const { engine } = sessionFor(CELLS);
    expect(kinds(engine)).toEqual(["stage", "view"]);
  });

  it("once per frame, however often something changes", () => {
    const { session, engine } = sessionFor(CELLS);
    engine.told.length = 0;
    for (let slice = 0; slice < 20; slice += 1) session.apply(setSlice(2, slice));
    expect(engine.told).toEqual([]);
    nextFrame();
    expect(engine.told).toEqual([{ view: expect.objectContaining({ focus: [512, 512, 19] }) }]);
  });

  it("a new size of the stage at once, because the picture is squeezed until it is known", () => {
    const { session, engine } = sessionFor(CELLS);
    engine.told.length = 0;
    session.setSurface({ ...SURFACE, width: 300, device: [600, 1592] });
    expect(engine.told).toEqual([{ stage: expect.objectContaining({ size: [600, 1592] }) }]);
    nextFrame();
    expect(engine.told).toHaveLength(1);
  });

  it("nothing if nothing is new", () => {
    const { session, engine } = sessionFor(CELLS);
    engine.told.length = 0;
    session.apply(setSlice(2, 48));
    session.apply(setDrawing({ isSmooth: false }));
    session.setSurface({ ...SURFACE });
    session.setConvention("neurological");
    nextFrame();
    expect(engine.told).toEqual([]);
  });

  it("nothing as long as the stage has no size", () => {
    const { session, engine } = withoutStage(CELLS);
    session.setSurface({ ...SURFACE, width: 0, height: 0 });
    session.apply(setTime(3));
    nextFrame();
    expect(engine.told).toEqual([]);
  });

  it("nothing about a stage that is hidden for a while", () => {
    const { session, engine } = sessionFor(CELLS);
    engine.told.length = 0;
    session.setSurface({ ...SURFACE, width: 0, height: 0 });
    nextFrame();
    expect(engine.told).toEqual([]);
    expect(session.tiles.get()[0]).toMatchObject({ width: SURFACE.width, height: SURFACE.height });
  });

  it("one movement for all of a frame, in their order", () => {
    const { session, engine } = sessionFor(SCAN);
    engine.told.length = 0;
    session.gesture(2, { kind: "pan", dx: 1, dy: 2 });
    session.gesture(2, { kind: "pan", dx: 3, dy: 4 });
    session.gesture(2, { kind: "zoom", factor: 2, x: 0, y: 0 });
    session.gesture(2, { kind: "pan", dx: 5, dy: 6 });
    session.gesture(1, { kind: "pan", dx: 7, dy: 8 });
    nextFrame();
    expect(engine.told).toEqual([
      { viewport: 2, gesture: { kind: "pan", dx: 4, dy: 6 } },
      { viewport: 2, gesture: { kind: "zoom", factor: 2, x: 0, y: 0 } },
      { viewport: 2, gesture: { kind: "pan", dx: 5, dy: 6 } },
      { viewport: 1, gesture: { kind: "pan", dx: 7, dy: 8 } },
    ]);
  });

  it("what is played or filmed, and when that is over", () => {
    const { session, engine } = sessionFor(CELLS);
    session.onReport(reportOn(session));
    const playing = () => {
      nextFrame();
      const views = engine.told.flatMap((one) => ("view" in one ? [one.view] : []));
      const { playing, stepMs } = views[views.length - 1];
      return [playing, stepMs];
    };
    expect(playing()).toEqual([null, null]);
    session.player.play(2);
    expect(playing()).toEqual(["z", 100]);
    session.apply(setSpeed(20));
    expect(playing()).toEqual(["z", 50]);
    session.player.pause();
    expect(playing()).toEqual([null, null]);
    // A video takes every picture in full, however long that needs.
    session.goThrough("time");
    expect(playing()).toEqual(["time", null]);
    session.goThrough(null);
    expect(playing()).toEqual([null, null]);
  });

  it("nothing more once the file was left, not even what was still to be told", () => {
    const { session, engine } = sessionFor(CELLS);
    engine.told.length = 0;
    session.apply(setSlice(2, 3));
    session.close();
    nextFrame();
    expect(engine.told).toEqual([]);
  });

  it("nothing about what is done to a file that was left", () => {
    const { session, engine } = sessionFor(CELLS, { isPointSet: true });
    session.onReport(reportOn(session));
    session.close();
    engine.told.length = 0;
    engine.probes.length = 0;
    session.apply(setSlice(2, 7));
    session.gesture(2, { kind: "fit" });
    session.setSurface({ ...SURFACE, width: 300 });
    session.setConvention("radiological");
    session.setPointer([386, 398]);
    session.setPointer(null);
    session.retry();
    nextFrame();
    expect(engine.told).toEqual([]);
    expect(engine.probes).toEqual([]);
    expect(session.state.get().point[2]).toBe(48);
  });
});

describe("what the engine was asked before the file was shown", () => {
  const LIKE: FileLike = { size: [64, 64, 20], channels: [{}] };
  const WINDOW = { low: 3, high: 90 };
  const glimpse = contrastLike({ low: 5, high: 60 }, { isFinal: false });
  const open = async (
    looks: { glance?: Contrast | null; full?: Promise<Contrast | null> },
    like = LIKE,
  ) => {
    const { glance, full } = looks;
    const { session, engine } = sessionFor(like, {}, undefined, {
      looks: { glance: glance === undefined ? undefined : Promise.resolve(glance), full },
    });
    session.onReport(reportOn(session));
    await vi.advanceTimersByTimeAsync(0);
    const asked = () =>
      [...engine.contrasts, ...engine.contrastsInSight].map(({ isGlance }) =>
        isGlance ? "glance" : "full",
      );
    return { window: () => session.state.get().channels[0].window, asked };
  };

  it("is not asked again, but what it has left open is", async () => {
    expect((await open({})).asked()).toEqual(["glance"]);
    const known = await open({ glance: contrastLike(WINDOW) });
    expect([known.window(), known.asked()]).toEqual([WINDOW, []]);
    expect((await open({ glance: glimpse })).asked()).toEqual(["full"]);
    expect((await open({ glance: null })).asked()).toEqual(["full"]);
  });

  it("is not asked again either for a slice that is there before the coarser levels", async () => {
    const stack: FileLike = { ...LIKE, levels: 3, computedFrom: 1 };
    expect((await open({}, stack)).asked()).toEqual(["glance"]);
    const known = await open({ glance: contrastLike(WINDOW) }, stack);
    expect([known.window(), known.asked()]).toEqual([WINDOW, []]);
  });

  it("is waited for if it is still on its way", async () => {
    let answer: (contrast: Contrast) => void = () => {};
    const full = new Promise<Contrast>((resolve) => (answer = resolve));
    const { window, asked } = await open({ glance: glimpse, full });
    answer(contrastLike(WINDOW));
    await vi.advanceTimersByTimeAsync(0);
    expect([window(), asked()]).toEqual([WINDOW, []]);
  });

  it("is asked again if it fails", async () => {
    const full = Promise.reject(new LensDataError("server", "502"));
    const { asked } = await open({ glance: glimpse, full });
    expect(asked()).toEqual([]);
    await vi.advanceTimersByTimeAsync(250);
    expect(asked()).toEqual(["full"]);
  });
});

describe("a report", () => {
  it("says where the cameras are. One that no tile shows stays as it was", () => {
    const { session } = sessionFor(SCAN);
    session.apply(chooseView("volume"));
    session.onReport(reportOn(session));
    const [volume] = session.keep().cameras;
    session.apply(chooseView("2d"));
    session.onReport(reportOn(session));
    expect(session.keep().cameras.map(({ camera }) => camera.kind)).toEqual(["volume", "plane"]);
    expect(session.keep().cameras).toContainEqual(volume);
  });

  it("changes nothing after the file was left", () => {
    const { session } = sessionFor(SCAN);
    session.onReport(reportOn(session));
    const kept = session.keep();
    session.close();
    session.onReport(reportOn(session, { viewports: [], problem: "changed" }));
    expect(session.report.get()?.problem).toBeNull();
    expect(session.keep()).toEqual(kept);
  });
});

describe("a place on the stage", () => {
  it("is not known before the engine has shown the tiles as they are now", () => {
    const { session } = sessionFor(SCAN, { point: [100, 100, 20] });
    session.onReport(reportOn(session));
    session.apply(chooseView("slices"));
    const [axial] = session.tiles.get();
    expect(session.planeOf(axial)).toBeNull();
    expect(session.spotIn(axial, middleOf(axial))).toBeNull();
    expect(session.pointIn(axial)).toBeNull();
    session.onReport(reportOn(session));
    expect(session.spotIn(axial, middleOf(axial))?.place).toEqual([255.5, 255.5, 20]);
    expect(session.pointIn(axial)).not.toBeNull();
  });

  it("belongs to the slice on screen while the next one loads", () => {
    const { session } = sessionFor(CELLS);
    session.onReport(reportOn(session));
    session.apply(setSlice(2, 90));
    session.apply(setTime(5));
    expect(session.spotAt([386, 398])).toMatchObject({ place: [511.5, 511.5, 48], time: 0 });
  });
});

it("lays out four tiles in Slices", () => {
  const { session } = sessionFor(SCAN);
  session.apply(chooseView("slices"));
  expect(session.tiles.get().map(({ id }) => id)).toEqual([2, 1, 0, 3]);
});

describe("the reading is taken", () => {
  const MIDDLE = middleOf({ id: 2, look: "z", x: 0, y: 0, ...SURFACE });
  const BESIDE: Vec2 = [MIDDLE[0], 1];
  /** What the engine was asked last, with all channels of that place. */
  const asked = ({ probes }: RecordingEngine) => {
    const { index, time } = probes[probes.length - 1];
    const same = probes.filter((probe) => isAlike([probe.index, probe.time], [index, time]));
    return { index, time, channels: same.flatMap(({ channels }) => channels) };
  };
  const open = (like: FileLike, change?: Parameters<typeof sessionFor>[1]) => {
    const all = sessionFor(like, change);
    all.session.onReport(reportOn(all.session));
    return all;
  };

  it("under the pointer, in the slice and at the time on screen", () => {
    const { session, engine } = open(CELLS);
    session.apply(setSlice(2, 90));
    session.apply(setTime(5));
    session.setPointer(MIDDLE);
    expect(asked(engine)).toMatchObject({ index: [512, 512, 48], time: 0, channels: [0, 1, 2] });
  });

  it("anew when the next slice is on screen or a channel is switched on", async () => {
    const { session, engine } = open(CELLS);
    session.setPointer(MIDDLE);
    session.apply(setSlice(2, 90));
    session.onReport(reportOn(session));
    session.apply(toggleChannel(3));
    await vi.advanceTimersByTimeAsync(100);
    expect(asked(engine)).toMatchObject({ index: [512, 512, 90], channels: [0, 1, 2, 3] });
  });

  it("nowhere while there is no pointer and no point", () => {
    const { session, engine } = open(SCAN);
    session.setPointer(MIDDLE);
    session.setPointer(null);
    expect(session.readings.reading.get()).toBeNull();
    session.setPointer(BESIDE);
    expect(session.readings.reading.get()).toBeNull();
    expect(engine.probes).toHaveLength(1);
  });

  it("at the point while the pointer is not over the data", () => {
    const { session } = open(SCAN);
    session.apply(putPoint([10, 20, 30]));
    session.onReport(reportOn(session));
    expect(session.readings.reading.get()?.sample).toEqual([10, 20, 30]);
    session.setPointer(BESIDE);
    expect(session.readings.reading.get()?.sample).toEqual([10, 20, 30]);
    // In the slice on screen, while the next one is on its way.
    session.apply(setSlice(2, 31));
    expect(session.readings.reading.get()?.sample).toEqual([10, 20, 30]);
    session.onReport(reportOn(session));
    expect(session.readings.reading.get()?.sample).toEqual([10, 20, 31]);
    session.setPointer(MIDDLE);
    expect(session.readings.reading.get()?.sample).toEqual([256, 256, 31]);
    session.setPointer(null);
    session.apply(dropPoint());
    expect(session.readings.reading.get()).toBeNull();
  });

  it("in the middle of the tile that has the focus by keyboard", () => {
    const { session } = open(SCAN);
    session.setFocus(2, true);
    expect(session.readings.reading.get()?.sample).toEqual([256, 256, 20]);
    // A mouse that lies beside the data has no say.
    session.setPointer(BESIDE);
    expect(session.readings.reading.get()?.sample).toEqual([256, 256, 20]);
    session.setPointer(null);
    session.setFocus(null);
    expect(session.readings.reading.get()).toBeNull();
    session.setFocus(2, false);
    expect(session.readings.reading.get()).toBeNull();
  });

  it("there also while a mouse rests on the data, until that moves", () => {
    const { session } = open(SCAN);
    const beside: Vec2 = [MIDDLE[0] + 100, MIDDLE[1]];
    session.setPointer(beside);
    session.setFocus(2, true);
    expect(session.readings.reading.get()?.sample).toEqual([256, 256, 20]);
    session.setPointer(beside);
    expect(session.readings.reading.get()?.sample).toEqual([322, 256, 20]);
  });

  it("nowhere in a video while it plays, and once when it stops", () => {
    const { session, engine } = open(FILM);
    session.setPointer(MIDDLE);
    const channels = [0, 1, 2];
    expect(engine.probes).toHaveLength(channels.length);
    session.player.play("time");
    for (let step = 1; step <= 8; step += 1) {
      vi.advanceTimersByTime(100);
      session.onReport(reportOn(session));
      session.setPointer([MIDDLE[0] + step, MIDDLE[1]]);
    }
    expect(engine.probes).toHaveLength(channels.length);
    expect(session.readings.reading.get()).toBeNull();
    session.player.pause();
    const { time } = session.state.get();
    expect(time).toBeGreaterThan(3);
    expect(engine.probes).toHaveLength(2 * channels.length);
    expect(asked(engine)).toMatchObject({ time, channels });
    // Anything else can be read while it plays.
    const other = open(CELLS);
    other.session.setPointer(MIDDLE);
    other.session.player.play("time");
    for (let step = 1; step <= 8; step += 1) {
      vi.advanceTimersByTime(100);
      other.session.onReport(reportOn(other.session));
    }
    expect(asked(other.engine).time).toBeGreaterThan(3);
  });

  it("in Slices where the lines meet, for the slice that was read last", () => {
    const { session } = open(SCAN, { view: "slices", point: [10, 20, 30] });
    expect(session.readings.reading.get()).toMatchObject({ sample: [10, 20, 30], across: 2 });
    const coronal = session.tiles.get()[1];
    session.setPointer(middleOf(coronal));
    expect(session.readings.reading.get()).toMatchObject({ sample: [256, 20, 20], across: 1 });
    session.setPointer(null);
    expect(session.readings.reading.get()).toMatchObject({ sample: [10, 20, 30], across: 1 });
    session.apply(setDrawing({ hasCrosshair: false }));
    expect(session.readings.reading.get()).toBeNull();
  });

  it("out of what the volume has brought, if the slice is cut from that", () => {
    const { session, engine } = open(SCAN, { across: 1 });
    const [report] = reportOn(session).viewports;
    for (const fromVolume of [false, true]) {
      const plane = report.plane && { ...report.plane, fromVolume };
      session.onReport(reportOn(session, { viewports: [{ ...report, plane }] }));
      session.setPointer(MIDDLE);
      session.setPointer(null);
    }
    expect(engine.probes.map(({ across }) => across)).toEqual([1, 2]);
  });

  it("nowhere in a volume", () => {
    const { session } = open(SCAN, { view: "volume", isPointSet: true });
    session.setPointer(MIDDLE);
    session.setFocus(3, true);
    expect(session.readings.reading.get()).toBeNull();
  });

  it("over all slices of the file that a thick slice is made of", () => {
    const { session, engine } = open(SCAN, { thickness: 20, projection: "minimum" });
    session.setPointer(MIDDLE);
    expect(engine.probes.map(({ index }) => index[2])).toEqual([19, 20, 21, 22]);
    expect(session.readings.reading.get()?.thick).toEqual({
      first: 19,
      count: 4,
      projection: "minimum",
    });
  });

  it("over no more slices than there are", () => {
    const { session, engine } = open(SCAN, { thickness: 20, point: [256, 256, 39] });
    session.setPointer(MIDDLE);
    expect(engine.probes.map(({ index }) => index[2])).toEqual([38, 39]);
  });

  it("in one slice of labels, however thick it was set", () => {
    const { session, engine } = open(ORGANS, { thickness: 20 });
    session.setPointer(MIDDLE);
    expect(engine.probes).toHaveLength(1);
  });

  it("as an average over a thick slice of a colour picture", () => {
    const { session } = open({ ...PHOTO, size: [900, 900, 40] }, { thickness: 3 });
    session.setPointer(MIDDLE);
    expect(session.readings.reading.get()?.thick?.projection).toBe("mean");
  });

  it("again where it could not be, once the session is back", async () => {
    const { session, engine } = open(SCAN);
    session.setPointer(MIDDLE);
    engine.probes[0].fail(new Error("signed out"));
    session.onReport(reportOn(session, { problem: "signed-out" }));
    await vi.advanceTimersByTimeAsync(0);
    expect(session.readings.reading.get()?.values).toEqual([{ channel: 0, value: null }]);
    session.onReport(reportOn(session, { problem: "signed-out", loading: 1 }));
    expect(engine.probes).toHaveLength(1);
    session.onReport(reportOn(session));
    expect(engine.probes).toHaveLength(2);
  });
});

describe("if nothing can be read, although the picture is complete,", () => {
  const VALUE = [{ code: "37", physical: 37 }];
  const [HERE, THERE]: Vec2[] = [
    [386, 398],
    [300, 300],
  ];
  const setUp = () => {
    // With a window in the file nothing is asked for beside the values.
    const all = sessionFor({ ...SCAN, channels: [{ window: { low: 0, high: 80 } }] });
    const { session, engine } = all;
    session.onReport(reportOn(session));
    const said = () => session.notices.notice.get()?.text ?? null;
    const settled = () => vi.advanceTimersByTimeAsync(0);
    /** The newest question has this answer, or none for this reason. */
    const answer = async (failure?: Failure) => {
      const { answer, fail } = engine.probes[engine.probes.length - 1];
      if (failure) fail(new LensDataError(failure, "no chunk"));
      else answer(VALUE);
      await settled();
    };
    return { ...all, said, answer };
  };

  it.each<[Failure, string]>([
    ["signed-out", "Your session has ended"],
    ["changed", "This view is out of date"],
    ["not-allowed", "You no longer have access to this file"],
  ])("it is said why: %s", async (failure, words) => {
    const { session, said, answer } = setUp();
    session.setPointer(HERE);
    await answer(failure);
    expect(said()).toBe(words);
    session.apply(setTime(0));
    session.onReport(reportOn(session, { loading: 1 }));
    expect(said()).toBe(words);
  });

  it("but not if it is only this place", async () => {
    const { session, said, answer } = setUp();
    session.setPointer(HERE);
    await answer("damaged");
    expect(said()).toBeNull();
  });

  it("that holds until the same can be read, whatever was loaded before", async () => {
    const { session, engine, said, answer } = setUp();
    const changes = vi.fn();
    session.setPointer(HERE);
    await answer("signed-out");
    session.notices.notice.subscribe(changes);
    session.setPointer(THERE);
    await answer();
    session.retry();
    const [lost, , there, again] = engine.probes;
    expect(again).toMatchObject({ index: lost.index, time: lost.time, channels: lost.channels });
    there.answer(VALUE);
    await answer("signed-out");
    expect(changes).not.toHaveBeenCalled();
    session.retry();
    expect(said()).toBe("Your session has ended");
    await answer();
    expect(said()).toBeNull();
    // There is nothing left to ask for.
    const { length } = engine.probes;
    session.setPointer(null);
    session.retry();
    expect(engine.probes).toHaveLength(length);
  });

  it("another try may say something else, also if nobody reads anything meanwhile", async () => {
    const { session, said, answer } = setUp();
    session.setPointer(HERE);
    await answer("signed-out");
    session.setPointer(null);
    session.retry();
    await answer("not-allowed");
    expect(said()).toBe("You no longer have access to this file");
    session.retry();
    await answer();
    expect(said()).toBeNull();
  });

  it("another try ends that if it fails for another reason, until it is said again", async () => {
    const { session, said, answer } = setUp();
    session.setPointer(HERE);
    await answer("signed-out");
    session.setPointer(null);
    session.retry();
    await answer("damaged");
    expect(said()).toBeNull();
    session.setPointer(THERE);
    await answer("signed-out");
    expect(said()).toBe("Your session has ended");
  });

  it.each<Failure>(["offline", "server"])(
    "another try does not end with the first trouble: %s",
    async (failure) => {
      const { session, engine, said, answer } = setUp();
      session.setPointer(HERE);
      await answer("signed-out");
      session.setPointer(null);
      session.retry();
      await answer(failure);
      expect(said()).toBe("Your session has ended");
      // Whoever comes back once more does not ask twice.
      session.retry();
      expect(engine.probes).toHaveLength(2);
      await vi.advanceTimersByTimeAsync(5000);
      expect(engine.probes).toHaveLength(3);
      await answer("signed-out");
      expect(said()).toBe("Your session has ended");
      session.retry();
      expect(engine.probes).toHaveLength(4);
      await answer();
      expect(said()).toBeNull();
    },
  );

  it("another try ends with the file", async () => {
    const { session, engine, answer } = setUp();
    session.setPointer(HERE);
    await answer("signed-out");
    session.setPointer(null);
    session.retry();
    session.close();
    const [, again] = engine.probes;
    expect(again.signal?.aborted).toBe(true);
  });

  it("it is said why to somebody who asks for Auto", async () => {
    const { session, engine, said } = setUp();
    void session.windows.setAuto(0);
    engine.contrasts[0].fail(new LensDataError("signed-out", "401"));
    await vi.advanceTimersByTimeAsync(0);
    expect(said()).toBe("Your session has ended");
  });
});

describe("a place is read for the menu", () => {
  const AT: Vec2 = [386, 398];
  const open = () => {
    const all = sessionFor(SCAN);
    all.session.onReport(reportOn(all.session));
    return all;
  };
  const { signal } = new AbortController();

  it("as it was then, wherever the pointer and the slice go meanwhile", async () => {
    const { session, engine } = open();
    const read = session.readerAt(AT);
    session.setPointer([300, 300]);
    session.apply(setSlice(2, 3));
    session.onReport(reportOn(session));
    const reading = read?.(signal);
    engine.probes[engine.probes.length - 1].answer([{ code: "37", physical: 37 }]);
    expect(await reading).toMatchObject({
      sample: [256, 256, 20],
      values: [{ channel: 0, value: { physical: 37 } }],
    });
  });

  it("and says so if it cannot be", async () => {
    const { session, engine } = open();
    const reading = session.readerAt(AT)?.(signal);
    engine.probes[0].fail(new Error("damaged"));
    expect(await reading).toMatchObject({ values: [{ channel: 0, value: null }] });
  });

  it("only where there is data, and only in the open file", async () => {
    const { session, engine } = open();
    expect(session.readerAt([AT[0], 1])).toBeNull();
    const reading = session.readerAt(AT)?.(signal);
    session.close();
    expect(engine.probes.map(({ signal }) => signal?.aborted)).toEqual([true]);
    await expect(reading).rejects.toMatchObject({ name: "AbortError" });
    expect(session.readerAt(AT)).toBeNull();
  });
});

describe("the picture is saved", () => {
  it("with what was set a moment ago", async () => {
    const { session, engine } = sessionFor(SCAN);
    engine.told.length = 0;
    session.apply(setSlice(2, 7));
    // The engine takes the picture after everything that it was told before.
    const take = engine.capture.bind(engine);
    const capture = vi.spyOn(engine, "capture").mockImplementation(() => {
      expect(kinds(engine)).toEqual(["view"]);
      return take();
    });
    await session.capture();
    expect(capture).toHaveBeenCalledOnce();
  });

  it("not of a file that was left before, even if it was complete", async () => {
    const { session, engine } = sessionFor(SCAN);
    const capture = vi.spyOn(engine, "capture");
    session.onReport(reportOn(session));
    session.close();
    await expect(session.capture()).rejects.toThrow(expect.objectContaining({ name: "AbortError" }));
    expect(capture).not.toHaveBeenCalled();
  });
});

it("changes the tiles with the direction", () => {
  const { session } = sessionFor(SCAN);
  session.apply(chooseDirection(1));
  const ids: number[] = session.tiles.get().map(({ id }) => id);
  expect(ids).toEqual([1]);
  const point: Vec3 = session.state.get().point;
  expect(point).toEqual([256, 256, 20]);
});
