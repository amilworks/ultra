import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LensDataError, LensRefusedError } from "../engine/client";
import type { Contrast, Vec2, View } from "../engine/protocol";
import { NOTHING_FOUND } from "../model/contrast";
import type { Surface } from "../model/layout";
import { leaveMask, savedValue, setThreshold } from "../model/mask";
import type { SavedMask } from "../model/savedMasks";
import {
  putPoint,
  setDrawing,
  setLook,
  setSlice,
  setTime,
  setVolume,
  setWindow,
} from "../model/state";
import { setPreferences } from "../preferences";
import {
  CELLS,
  COLOR_STACK,
  contrastLike,
  DEEP_PHOTO,
  openedLike,
  PHOTO,
  reportOn,
  savedMask,
  SCAN,
  sessionFor,
  SHA,
  SURFACE,
  type FileLike,
} from "../testing";
import { LensController } from "./controller";
import { createMemory } from "./memory";
import type { LensSession } from "./session";
import { StandInEngine, StandInServer } from "./standIns";

vi.mock("../engine/client", async (original) => ({
  ...(await original<object>()),
  LensEngine: (await import("./standIns")).StandInEngine,
}));

/** The size of the stage, told by the test. */
const HIDDEN: Surface = { ...SURFACE, width: 0, height: 0 };
const stage = vi.hoisted((): { tell: (surface: Surface) => void; size: Surface | null } => ({
  tell: () => {},
  size: null,
}));
vi.mock("./surface", () => ({
  followSurface: (_element: HTMLElement, tell: (surface: Surface) => void) => {
    stage.tell = tell;
    const measure = () => tell(stage.size ?? HIDDEN);
    measure();
    return { measure, stop: () => (stage.tell = () => {}) };
  },
}));

const controllers: LensController[] = [];
let server: StandInServer;
let memory = createMemory();
let host: HTMLElement;

/** A viewer on the page. */
const mounted = (): LensController => {
  const controller = new LensController(memory);
  controllers.push(controller);
  controller.attach(host);
  return controller;
};
const settled = () => vi.advanceTimersByTimeAsync(0);
const engine = (): StandInEngine => StandInEngine.all[StandInEngine.all.length - 1];
const requestFor = (key: string, row = [key], name = "scan.tif") => ({
  key,
  name,
  row,
  url: `/files/${key}`,
  headers: {},
});
const addresses = () => server.requests.map(({ url }) => url);

const sessionOf = ({ status }: LensController): LensSession => {
  const present = status.get();
  if (present.kind !== "open") throw new Error(`it is not open: ${JSON.stringify(present)}`);
  return present.session;
};

/** What the server and the engine say when all goes well. */
const answer = async (controller: LensController, like: FileLike, facts: object = {}) => {
  server.last.answer(200, facts);
  await settled();
  engine().show(openedLike(like));
  await settled();
  // The controls of the picture before wait for the next one of the same file.
  if (controller.status.get().kind === "opening") await vi.advanceTimersByTimeAsync(250);
  return sessionOf(controller);
};
const openFile = (controller: LensController, key: string, like: FileLike, facts?: object) => {
  controller.open(requestFor(key));
  return answer(controller, like, facts);
};

const withMasks = (saved: SavedMask[], change: object = {}) => ({
  store: "store/1/",
  ultra: { masks: { source_sha256: SHA, may_save: true, saved } },
  ...change,
});

/** Moves the camera of the slices, as the engine reports it. */
const zoomTo = (session: LensSession, scale: number) => {
  const report = reportOn(session);
  const [viewport] = report.viewports;
  const camera = { ...viewport.camera, scale };
  session.onReport({ ...report, viewports: [{ ...viewport, camera, fitted: false }] });
};
/** Something on the way may answer although nobody waits any more. */
const ignoreAborts = () =>
  vi.stubGlobal("fetch", (url: string) => server.fetch(url, new AbortController()));
const placedScales = () =>
  engine().told.flatMap(({ gesture }) => (gesture?.kind === "place" ? [gesture.camera.scale] : []));

beforeEach(() => {
  vi.useFakeTimers();
  server = new StandInServer();
  vi.stubGlobal("fetch", server.fetch);
  vi.spyOn(console, "warn").mockImplementation(() => {});
  memory = createMemory();
  host = document.createElement("div");
  stage.size = SURFACE;
});
afterEach(() => {
  for (const controller of controllers.splice(0)) controller.detach();
  // The parked engine must not get into the next test.
  vi.runAllTimers();
  StandInEngine.all.length = 0;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("opening files one after the other", () => {
  it("shows a file once the server and the engine have answered", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    expect(controller.status.get()).toEqual({ kind: "opening" });
    server.last.answer(200);
    await settled();
    expect(controller.status.get()).toEqual({ kind: "opening" });
    engine().show(openedLike(SCAN));
    await settled();
    expect(sessionOf(controller).file.size).toEqual(SCAN.size);
  });

  it("tells the engine what to show in the moment in which the file is open", async () => {
    await openFile(mounted(), "a", SCAN);
    expect(engine().told.map((told) => Object.keys(told)[0])).toEqual(["stage", "view"]);
  });

  it("shows the second of two files that are chosen within a millisecond", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    const [a] = server.requests;
    controller.open(requestFor("b"));
    expect(a.signal.aborted).toBe(true);
    await answer(controller, CELLS, { store: "b" });
    a.answer(200, { store: "a" });
    await settled();
    expect(engine().documents.map(({ text }) => JSON.parse(text).store)).toEqual(["b"]);
    expect(sessionOf(controller).file.size).toEqual(CELLS.size);
  });

  it("does not take a late answer about one file for the next one", async () => {
    ignoreAborts();
    const controller = mounted();
    controller.open(requestFor("a"));
    controller.open(requestFor("b"));
    const [a, b] = server.requests;
    a.answer(200, { store: "a" });
    await settled();
    controller.setMeaning("labels");
    await settled();
    b.answer(200, { store: "b" });
    await settled();
    expect(engine().documents.map(({ text }) => JSON.parse(text).store)).toEqual(["b"]);
  });

  it("never shows a file that was left while the engine opened it", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(200);
    await settled();
    controller.open(requestFor("b"));
    await settled();
    expect(controller.status.get()).toEqual({ kind: "opening" });
    expect((await answer(controller, CELLS)).file.size).toEqual(CELLS.size);
  });

  it("never shows a file that was left in the moment in which it was open", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(200);
    await settled();
    engine().show(openedLike(SCAN));
    controller.open(requestFor("b"));
    await settled();
    expect(controller.status.get()).toEqual({ kind: "opening" });
    expect(engine().told).toEqual([]);
  });

  it("empties the stage at once and closes the file before", async () => {
    const controller = mounted();
    const before = await openFile(controller, "a", SCAN);
    const close = vi.spyOn(engine(), "close");
    controller.open(requestFor("b"));
    expect(close).toHaveBeenCalled();
    expect(controller.status.get()).toEqual({ kind: "opening" });
    engine().told = [];
    before.apply(setSlice(2, 3));
    before.gesture(2, { kind: "fit" });
    vi.advanceTimersByTime(100);
    expect(engine().told).toEqual([]);
  });

  it("does nothing to the next file with what was meant for the one before", async () => {
    const controller = mounted();
    await openFile(controller, "photo", PHOTO);
    controller.open(requestFor("b"));
    // The menu and the panel still belong to the photo.
    controller.setMeaning("intensity");
    controller.openPicture("2");
    await answer(controller, CELLS);
    expect(addresses()).toEqual(["/files/photo", "/files/b"]);
  });

  it("shows none while nobody knows which one comes next, and keeps what was set", async () => {
    const controller = mounted();
    (await openFile(controller, "a", SCAN)).apply(setSlice(2, 7));
    controller.close();
    expect(controller.status.get()).toEqual({ kind: "opening" });
    // There is nothing to try again.
    void controller.reopen();
    expect(server.requests).toHaveLength(1);
    expect((await openFile(controller, "a", SCAN)).state.get().point[2]).toBe(7);
  });

  it("ignores a report while no file is open", () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    engine().events.onReport(reportOn(sessionFor(SCAN).session));
    expect(controller.status.get()).toEqual({ kind: "opening" });
  });
});

describe("what was set for a file", () => {
  it("is there again after another one was open", async () => {
    const controller = mounted();
    const session = await openFile(controller, "a", SCAN);
    session.apply(setSlice(2, 7));
    session.apply(setWindow(0, { low: 5, high: 6 }));
    zoomTo(session, 0.25);
    await openFile(controller, "b", CELLS);
    expect(placedScales()).toEqual([]);

    const again = await openFile(controller, "a", SCAN);
    expect(again.state.get().point[2]).toBe(7);
    expect(again.state.get().channels[0].window).toEqual({ low: 5, high: 6 });
    expect(placedScales()).toEqual([0.25]);
  });

  it("outlives the viewer, which the workspace takes away between two files", async () => {
    const first = mounted();
    (await openFile(first, "a", SCAN)).apply(setSlice(2, 7));
    first.detach();
    const second = mounted();
    expect((await openFile(second, "a", SCAN)).state.get().point[2]).toBe(7);
  });

  it("does not hold for a file that has become another one", async () => {
    const controller = mounted();
    (await openFile(controller, "a", SCAN)).apply(setWindow(0, { low: 5, high: 6 }));
    void controller.reopen();
    const session = await answer(controller, { ...SCAN, size: [64, 64, 20] });
    expect(session.state.get().channels[0].window).toBeNull();
    expect(session.state.get().point).toEqual([32, 32, 10]);
  });

  it("knows what was found in the samples as long as they are the same", async () => {
    const controller = mounted();
    const known = { auto: { low: 1, high: 2 }, seen: { low: 0, high: 9 }, isFlat: true };
    const found = { ...NOTHING_FOUND, ...known };
    (await openFile(controller, "a", SCAN, { store: "1" })).windows.findings.set([found]);
    const same = await openFile(controller, "a", SCAN, { store: "1" });
    expect(same.windows.findings.get()).toEqual([found]);
    const changed = await openFile(controller, "a", SCAN, { store: "2" });
    expect(changed.windows.findings.get()).toEqual([NOTHING_FOUND]);
  });

  it("is not remembered without end", async () => {
    const controller = mounted();
    for (let file = 0; file < 300; file += 1) await openFile(controller, `${file}`, PHOTO);
    expect(memory.kept.size).toBeLessThanOrEqual(200);
    // The oldest are forgotten first.
    const session = await openFile(controller, "299", PHOTO);
    session.apply(putPoint([1, 2, 0]));
    controller.open(requestFor("0"));
    expect([...memory.kept.keys()].pop()).toContain("299");
  });
});

describe("the place", () => {
  const LABELS: FileLike = { ...SCAN, semantics: "labels", dataType: "uint8", channels: [{}] };

  it("is the same in files whose samples lie at the same places", async () => {
    const controller = mounted();
    const scan = await openFile(controller, "scan", SCAN);
    scan.apply(putPoint([10, 20, 30]));
    zoomTo(scan, 0.25);
    const labels = await openFile(controller, "labels", LABELS);
    expect(labels.state.get()).toMatchObject({ point: [10, 20, 30], isPointSet: true });
    expect(placedScales()).toEqual([0.25]);

    // Whichever of them was looked at last.
    labels.apply(putPoint([11, 21, 31]));
    const again = await openFile(controller, "scan", SCAN);
    expect(again.state.get().point).toEqual([11, 21, 31]);
    again.apply(putPoint([12, 22, 32]));
    const both = await openFile(controller, "labels", LABELS);
    expect(both.state.get().point).toEqual([12, 22, 32]);
  });

  it("is also shared if the workspace takes the viewer away in between", async () => {
    const first = mounted();
    (await openFile(first, "scan", SCAN)).apply(putPoint([10, 20, 30]));
    first.detach();
    const second = mounted();
    const labels = await openFile(second, "labels", LABELS);
    expect(labels.state.get().point).toEqual([10, 20, 30]);
  });

  it("is also shared if a file on another grid was open in between", async () => {
    const controller = mounted();
    (await openFile(controller, "scan", SCAN)).apply(putPoint([10, 20, 30]));
    await openFile(controller, "cells", CELLS);
    const labels = await openFile(controller, "labels", LABELS);
    expect(labels.state.get().point).toEqual([10, 20, 30]);
  });

  it("is not shared between files of another size or spacing", async () => {
    const controller = mounted();
    const scan = await openFile(controller, "scan", SCAN);
    scan.apply(putPoint([10, 20, 30]));
    zoomTo(scan, 0.25);
    const coarser = await openFile(controller, "coarser", { ...SCAN, spacing: [1, 1, 5] });
    expect(coarser.state.get().point).toEqual([256, 256, 20]);
    expect(placedScales()).toEqual([]);
  });

  it("takes neither the contrast nor the channels along", async () => {
    const controller = mounted();
    const one = await openFile(controller, "one", CELLS);
    one.apply(setTime(3));
    one.apply(setLook(0, { window: { low: 1, high: 2 }, color: { solid: "#123456" } }));
    const other = await openFile(controller, "other", CELLS);
    expect(other.state.get().time).toBe(3);
    expect(other.state.get().channels[0].window).toEqual({ low: 100, high: 2000 });
    expect(other.state.get().channels[0].color).toEqual({ solid: "#0000ff" });
  });
});

describe("one contrast for all files", () => {
  const WINDOW = { low: 5, high: 6 };
  const OTHER = { low: 7, high: 9 };
  const ROW = ["a", "b", "c"];
  const openOf = async (
    controller: LensController,
    key: string,
    like: FileLike = SCAN,
    row = ROW,
  ) => {
    controller.open(requestFor(key, row));
    return answer(controller, like);
  };
  const windowIn = (session: LensSession, channel = 0) =>
    session.state.get().channels[channel].window;

  it("is there with the first picture of the next one, and no other is looked for", async () => {
    const controller = mounted();
    (await openOf(controller, "a")).apply(setWindow(0, WINDOW));
    controller.setCommon(true);
    const next = await openOf(controller, "b");
    const views = engine().told.flatMap(({ view }) => (view ? [view.channels[0].window] : []));
    expect(views).toEqual([WINDOW]);
    const contrast = vi.spyOn(engine(), "contrast");
    next.onReport(reportOn(next));
    expect(contrast).not.toHaveBeenCalled();
  });

  it("is changed in any of them, for all", async () => {
    const controller = mounted();
    (await openOf(controller, "a")).apply(setWindow(0, WINDOW));
    controller.setCommon(true);
    const second = await openOf(controller, "b");
    second.apply(setLook(0, { window: OTHER, gamma: 2 }));
    second.apply(setDrawing({ hasMarks: true }));
    const { channels, hasMarks } = (await openOf(controller, "a")).state.get();
    expect(channels[0]).toMatchObject({ window: OTHER, gamma: 2 });
    expect(hasMarks).toBe(true);
    controller.setCommon(false);
    expect((await openOf(controller, "b")).state.get().hasMarks).toBe(false);
  });

  it("keeps the colours of a single channel while a file with several is open", async () => {
    const controller = mounted();
    const single: FileLike = { ...CELLS, channels: [{ name: "GFP" }] };
    const first = await openOf(controller, "a", single);
    controller.setCommon(true);
    const look = { window: WINDOW, color: { map: "magma" } } as const;
    first.apply(setLook(0, look));
    await openOf(controller, "b", { ...single, channels: [{ name: "GFP" }, { name: "RFP" }] });
    const next = await openOf(controller, "c", single);
    expect(next.state.get().channels[0]).toMatchObject(look);
  });

  it("begins with what is in sight, and nothing in sight changes when it ends", async () => {
    const controller = mounted();
    const first = await openOf(controller, "a");
    first.apply(setWindow(0, WINDOW));
    const before = first.state.get();
    controller.setCommon(true);
    expect(first.state.get()).toBe(before);
    const second = await openOf(controller, "b");
    controller.setCommon(false);
    expect(windowIn(second)).toEqual(WINDOW);
    expect(controller.common.get()).toEqual({ isOn: false, alone: [] });
  });

  it("takes a mask along with its threshold, and not what is saved with a file", async () => {
    const controller = mounted();
    const openMasked = async (key: string, code: number) => {
      controller.open(requestFor(key, ROW));
      return answer(controller, SCAN, withMasks([savedMask(code)]));
    };
    (await openMasked("a", 1310)).apply(setWindow(0, WINDOW));
    controller.setCommon(true);
    const second = await openMasked("b", 900);
    const { channels } = second.state.get();
    expect(channels[0]).toMatchObject({ isMask: true, threshold: 1310 });
    const saved = savedValue(second.file, second.state.get(), 0);
    expect(saved).toEqual({ value: 900, isInUse: false });
    second.apply(leaveMask(0));
    const first = await openMasked("a", 1310);
    expect(first.state.get().channels[0].isMask).toBe(false);
    controller.setCommon(false);
    expect((await openMasked("b", 900)).state.get().channels[0]).toMatchObject({
      isMask: true,
      threshold: "saved",
    });
  });

  it("gives every other file its own back when it ends", async () => {
    const controller = mounted();
    (await openOf(controller, "b")).apply(setWindow(0, OTHER));
    (await openOf(controller, "a")).apply(setWindow(0, WINDOW));
    controller.setCommon(true);
    expect(windowIn(await openOf(controller, "b"))).toEqual(WINDOW);
    expect(windowIn(await openOf(controller, "c"))).toEqual(WINDOW);
    await openOf(controller, "a");
    controller.setCommon(false);
    expect(windowIn(await openOf(controller, "b"))).toEqual(OTHER);
    // This one has never had one of its own, so it is looked for now.
    expect(windowIn(await openOf(controller, "c"))).toBeNull();
    expect(windowIn(await openOf(controller, "a"))).toEqual(WINDOW);
  });

  it("is not that of a channel in which nothing was found, unless somebody set it", async () => {
    const controller = mounted();
    const session = await openOf(controller, "a");
    controller.setCommon(true);
    const whole = { low: 0, high: 9 };
    session.windows.findings.set([{ ...NOTHING_FOUND, auto: whole, isFlat: true }]);
    session.apply((state) => ({
      ...state,
      channels: [{ ...state.channels[0], window: whole, isProvisional: false }],
    }));
    const next = await openOf(controller, "b");
    expect(windowIn(next)).toBeNull();
    next.apply(setWindow(0, WINDOW));
    expect(windowIn(await openOf(controller, "a"))).toEqual(WINDOW);
  });

  it("is not that of any colour of a picture in which nothing was found", async () => {
    const controller = mounted();
    const black = await openOf(controller, "a", DEEP_PHOTO);
    controller.setCommon(true);
    vi.spyOn(engine(), "contrast").mockResolvedValue(null as never);
    const { viewports, ...report } = reportOn(black);
    const channels = viewports[0].channels.map((color) => ({ ...color, range: [0, 0] as Vec2 }));
    black.onReport({ ...report, viewports: [{ ...viewports[0], channels }] });
    await settled();
    expect(windowIn(black)).toEqual({ low: 0, high: 65_535 });
    const next = await openOf(controller, "b", DEEP_PHOTO);
    expect([0, 1, 2].map((color) => windowIn(next, color))).toEqual([null, null, null]);
  });

  it("says for which channels no other file has one like it, once there was another", async () => {
    const controller = mounted();
    await openOf(controller, "a");
    controller.setCommon(true);
    expect(controller.common.get()).toEqual({ isOn: true, alone: [] });
    await openOf(controller, "c", { ...SCAN, semantics: "labels", channels: [{ name: "Cells" }] });
    await openOf(controller, "a");
    expect(controller.common.get()).toEqual({ isOn: true, alone: [] });
    await openOf(controller, "b", CELLS);
    expect(controller.common.get()).toEqual({ isOn: true, alone: [0, 1, 2, 3] });
    await openOf(controller, "c", { ...CELLS, channels: [{ name: "GFP" }, { name: "RFP" }] });
    expect(controller.common.get()).toEqual({ isOn: true, alone: [1] });
    await openOf(controller, "b", CELLS);
    expect(controller.common.get()).toEqual({ isOn: true, alone: [0, 2, 3] });
  });

  it("knows the other files that were open before it began, but none of another row", async () => {
    const controller = mounted();
    const [dapi, gfp] = ["DAPI", "GFP"].map((name) => ({ ...CELLS, channels: [{ name }] }));
    await openOf(controller, "x", dapi, ["x"]);
    await openOf(controller, "a", gfp);
    await openOf(controller, "b", gfp);
    await openOf(controller, "c", dapi);
    controller.setCommon(true);
    expect(controller.common.get()).toEqual({ isOn: true, alone: [0] });
    await openOf(controller, "a", gfp);
    expect(controller.common.get()).toEqual({ isOn: true, alone: [] });
  });

  it("is there again with the same files, and with one that is opened beside them", async () => {
    const first = mounted();
    (await openOf(first, "a")).apply(setWindow(0, WINDOW));
    first.setCommon(true);
    first.detach();
    const second = mounted();
    expect(windowIn(await openOf(second, "x", SCAN, ["x"]))).toBeNull();
    expect(second.common.get().isOn).toBe(false);
    expect(windowIn(await openOf(second, "x", SCAN, ["x", "b"]))).toEqual(WINDOW);
    expect(windowIn(await openOf(second, "x", SCAN, ["x"]))).toEqual(WINDOW);
    expect(second.common.get().isOn).toBe(true);
  });

  it("stays when another row gets its own, and when that ends", async () => {
    const controller = mounted();
    const others = ["x", "y"];
    (await openOf(controller, "a")).apply(setWindow(0, WINDOW));
    controller.setCommon(true);
    (await openOf(controller, "x", SCAN, others)).apply(setWindow(0, OTHER));
    controller.setCommon(true);
    expect(windowIn(await openOf(controller, "b"))).toEqual(WINDOW);
    expect(windowIn(await openOf(controller, "y", SCAN, others))).toEqual(OTHER);
    controller.setCommon(false);
    expect(windowIn(await openOf(controller, "c"))).toEqual(WINDOW);
    expect(controller.common.get().isOn).toBe(true);
  });

  it("is a single one for a file that comes from one row into another", async () => {
    const controller = mounted();
    (await openOf(controller, "a")).apply(setWindow(0, WINDOW));
    controller.setCommon(true);
    (await openOf(controller, "x", SCAN, ["x", "y"])).apply(setWindow(0, OTHER));
    controller.setCommon(true);
    expect(windowIn(await openOf(controller, "x", SCAN, ["a", "x"]))).toEqual(WINDOW);
    controller.setCommon(false);
    expect(windowIn(await openOf(controller, "x", SCAN, ["x"]))).toEqual(WINDOW);
    expect(controller.common.get().isOn).toBe(false);
  });

  it("is also one for the pictures of a store, and not for labels", async () => {
    const controller = mounted();
    const images = ["0", "1"].map((path) => ({ path, name: null }));
    const pictures: FileLike = { ...SCAN, images };
    (await openFile(controller, "a", pictures, { image: "0" })).apply(setWindow(0, WINDOW));
    controller.setCommon(true);
    controller.openPicture("1");
    expect(windowIn(await answer(controller, pictures, { image: "1" }))).toEqual(WINDOW);
    controller.setMeaning("labels");
    await answer(controller, { ...pictures, semantics: "labels" }, { image: "1" });
    expect(controller.common.get().isOn).toBe(false);
    controller.openPicture("0");
    expect(windowIn(await answer(controller, pictures, { image: "0" }))).toEqual(WINDOW);
  });
});

describe("a store that holds several pictures", () => {
  const PICTURES: FileLike = {
    ...SCAN,
    images: ["0", "1"].map((path) => ({ path, name: null })),
  };

  it("opens the one that was chosen, now and when the file returns", async () => {
    const controller = mounted();
    await openFile(controller, "a", PICTURES, { image: "0" });
    expect(controller.status.get()).toMatchObject({ picture: "0" });
    controller.openPicture("1");
    expect(server.last.url).toBe("/files/a?image=1");
    await answer(controller, PICTURES, { image: "1" });
    expect(controller.status.get()).toMatchObject({ picture: "1" });
    await openFile(controller, "b", CELLS);
    controller.open(requestFor("a"));
    expect(server.last.url).toBe("/files/a?image=1");
  });

  it("remembers each picture under its own name, also the one that came first", async () => {
    const controller = mounted();
    const first = await openFile(controller, "a", PICTURES, { image: "0" });
    first.apply(setWindow(0, { low: 5, high: 6 }));
    controller.openPicture("1");
    const second = await answer(controller, PICTURES, { image: "1" });
    expect(second.state.get().channels[0].window).toBeNull();
    controller.openPicture("0");
    const again = await answer(controller, PICTURES, { image: "0" });
    expect(again.state.get().channels[0].window).toEqual({ low: 5, high: 6 });
  });

  it("asks for the chosen picture again after the server did not answer", async () => {
    const controller = mounted();
    await openFile(controller, "a", PICTURES, { image: "0" });
    controller.openPicture("1");
    server.last.answer(500);
    await settled();
    void controller.reopen();
    expect(server.last.url).toBe("/files/a?image=1");
  });

  describe("shows the picture from before if the chosen one cannot be opened", () => {
    const REFUSED = "Picture “1” couldn’t be opened";
    const said = (controller: LensController) =>
      sessionOf(controller).notices.notice.get()?.text ?? null;
    const refuse = async (status = 422, content?: object) => {
      server.last.answer(status, content);
      await settled();
    };

    it.each<[number, object | undefined, string]>([
      [404, undefined, "It is no longer in this file"],
      [415, { reason: "data_type" }, "Its data type isn’t supported"],
      [422, { reason: "metadata" }, "Its metadata is missing or not valid"],
    ])("as it was, and says why, after an answer %i", async (status, content, why) => {
      const controller = mounted();
      const first = await openFile(controller, "a", PICTURES, { image: "0" });
      first.apply(setSlice(2, 7));
      first.apply(setWindow(0, { low: 5, high: 6 }));
      zoomTo(first, 0.25);
      controller.openPicture("1");
      await refuse(status, content);
      const again = await answer(controller, PICTURES, { image: "0" });
      expect(addresses()).toEqual(["/files/a", "/files/a?image=1", "/files/a"]);
      expect(controller.status.get()).toMatchObject({ picture: "0" });
      expect(again.state.get()).toEqual(first.state.get());
      expect(placedScales()).toEqual([0.25]);
      expect(said(controller)).toBe(`${REFUSED}. ${why}`);
    });

    it("by the engine", async () => {
      const controller = mounted();
      await openFile(controller, "a", PICTURES, { image: "0" });
      controller.openPicture("1");
      server.last.answer(200, { image: "1" });
      await settled();
      engine().refuse(new LensRefusedError("not such a picture"));
      await settled();
      await answer(controller, PICTURES, { image: "0" });
      expect(said(controller)).toBe(REFUSED);
    });

    it("and calls it what it is called in the list", async () => {
      const images = [{ path: "0", name: null }, { path: "1", name: "Overview" }];
      const controller = mounted();
      await openFile(controller, "a", { ...SCAN, images }, { image: "0" });
      controller.openPicture("1");
      await refuse();
      await answer(controller, { ...SCAN, images }, { image: "0" });
      expect(said(controller)).toBe("Picture “Overview” couldn’t be opened");
    });

    it("and if that is gone as well, the first one", async () => {
      const controller = mounted();
      await openFile(controller, "a", PICTURES, { image: "0" });
      controller.openPicture("2");
      await answer(controller, PICTURES, { image: "2" });
      controller.openPicture("1");
      await refuse();
      expect(server.last.url).toBe("/files/a?image=2");
      await refuse(404);
      expect(server.last.url).toBe("/files/a");
      await answer(controller, PICTURES, { image: "0" });
      // This is the one that somebody waits for.
      expect(said(controller)).toBe(REFUSED);
    });

    it("but leaves the file to the other viewer if none of them can be shown", async () => {
      const controller = mounted();
      await openFile(controller, "a", PICTURES, { image: "0" });
      controller.openPicture("1");
      await refuse();
      await refuse(422, { reason: "damaged" });
      expect(controller.status.get()).toEqual({ kind: "refused", isDamaged: true });
      expect(server.requests).toHaveLength(3);
    });

    it("also if it was open the last time", async () => {
      const controller = mounted();
      memory.pictures.set("a", "1");
      controller.open(requestFor("a"));
      expect(server.last.url).toBe("/files/a?image=1");
      await refuse(404);
      await answer(controller, PICTURES, { image: "0" });
      expect(said(controller)).toBe(`${REFUSED}. It is no longer in this file`);
      // Nobody is told about it again.
      await openFile(controller, "b", CELLS);
      await openFile(controller, "a", PICTURES, { image: "0" });
      expect(server.last.url).toBe("/files/a");
      expect(said(controller)).toBeNull();
    });

    it("also if the server first does not answer, or somebody has to sign in", async () => {
      const controller = mounted();
      await openFile(controller, "a", PICTURES, { image: "0" });
      controller.openPicture("1");
      await refuse();
      await refuse(500);
      expect(controller.status.get()).toEqual({ kind: "problem", problem: "unavailable" });
      void controller.reopen();
      await refuse(401);
      window.dispatchEvent(new Event("focus"));
      await answer(controller, PICTURES, { image: "0" });
      expect(said(controller)).toBe(REFUSED);
    });

    it("but never one of the file that was open before", async () => {
      const controller = mounted();
      await openFile(controller, "a", PICTURES, { image: "0" });
      for (const image of ["1", "0"]) {
        controller.openPicture(image);
        await answer(controller, PICTURES, { image });
      }
      memory.pictures.set("b", "2");
      controller.open(requestFor("b"));
      expect(server.last.url).toBe("/files/b?image=2");
      await refuse(404);
      expect(server.last.url).toBe("/files/b");
    });

    it("unless another file is chosen, which has nothing to do with it", async () => {
      const controller = mounted();
      await openFile(controller, "a", PICTURES, { image: "0" });
      controller.openPicture("1");
      await refuse();
      await openFile(controller, "b", CELLS);
      expect(said(controller)).toBeNull();
    });

    it("each time, and speaks of the one that was chosen last", async () => {
      const controller = mounted();
      await openFile(controller, "a", PICTURES, { image: "0" });
      for (const path of ["1", "2"]) {
        controller.openPicture(path);
        await refuse();
        await answer(controller, PICTURES, { image: "0" });
        expect(said(controller)).toBe(`Picture “${path}” couldn’t be opened`);
      }
    });
  });
});

describe("what the numbers of a picture are", () => {
  it("can be said anew, and each meaning has settings of its own", async () => {
    const controller = mounted();
    const colors: FileLike = { ...PHOTO, size: [64, 64, 20] };
    const picture = await openFile(controller, "a", colors);
    picture.apply(putPoint([1, 2, 3]));
    picture.apply(setLook(0, { gamma: 2 }));

    controller.setMeaning("intensity");
    const channels = await answer(controller, { ...colors, semantics: "intensity" });
    expect(channels.state.get().channels[0].gamma).toBe(1);
    expect(channels.state.get().point).toEqual([1, 2, 3]);

    controller.setMeaning("rgb");
    const again = await answer(controller, colors);
    expect(again.state.get().channels[0].gamma).toBe(2);
    // The server is told each time, and only once.
    expect(addresses()).toEqual([
      "/files/a",
      "/files/a?semantics=intensity",
      "/files/a?semantics=rgb",
    ]);
  });

  it("decides how a volume can be drawn: colours have no surface", async () => {
    const channels: FileLike = { ...COLOR_STACK, semantics: "intensity" };
    const controller = mounted();
    const mode = () => sessionOf(controller).state.get().volume.mode;
    await openFile(controller, "a", channels);
    sessionOf(controller).apply(setVolume({ mode: "surface" }));
    controller.setMeaning("rgb");
    await answer(controller, COLOR_STACK);
    expect(mode()).toBe("composite");
    controller.setMeaning("intensity");
    await answer(controller, channels);
    expect(mode()).toBe("surface");
  });

  it("decides whether they have a contrast: names of things have none", async () => {
    const names: FileLike = { ...SCAN, semantics: "labels", channels: [{}] };
    const controller = mounted();
    const window = () => sessionOf(controller).state.get().channels[0].window;
    const take = async (semantics: "labels" | "intensity") => {
      controller.setMeaning(semantics);
      await answer(controller, { ...names, semantics });
    };
    await openFile(controller, "a", names);
    const whole = window();
    await take("intensity");
    expect(window()).toBeNull();
    sessionOf(controller).apply(setWindow(0, { low: 5, high: 6 }));
    await take("labels");
    expect(window()).toEqual(whole);
    await take("intensity");
    expect(window()).toEqual({ low: 5, high: 6 });
  });

  it("is remembered when the file returns", async () => {
    const controller = mounted();
    const channels: FileLike = { ...PHOTO, semantics: "intensity" };
    await openFile(controller, "a", PHOTO);
    controller.setMeaning("intensity");
    await answer(controller, channels);
    await openFile(controller, "b", CELLS);

    controller.open(requestFor("a"));
    server.last.answer(200, { ultra: { semantics: "rgb" } });
    await settled();
    expect(engine().documents).toHaveLength(3);
    await answer(controller, channels, { ultra: { semantics: "intensity" } });
    expect(addresses().slice(-2)).toEqual(["/files/a", "/files/a?semantics=intensity"]);
    expect(sessionOf(controller).file.isRgb).toBe(false);
  });

  it("is not asked for again if the server says the same of its own accord", async () => {
    const controller = mounted();
    memory.meanings.set(JSON.stringify(["a", ""]), "labels");
    await openFile(controller, "a", { ...SCAN, semantics: "labels" }, { ultra: { semantics: "labels" } });
    expect(addresses()).toEqual(["/files/a"]);
  });

  it("belongs to one picture of a store that holds several", async () => {
    const controller = mounted();
    const images = ["0", "1"].map((path) => ({ path, name: null }));
    const pictures: FileLike = { ...SCAN, images };
    await openFile(controller, "a", pictures, { image: "0" });
    controller.setMeaning("labels");
    await answer(controller, { ...pictures, semantics: "labels" }, { image: "0" });
    controller.openPicture("1");
    await answer(controller, pictures, { image: "1" });
    controller.openPicture("0");
    server.last.answer(200, { image: "0" });
    await settled();
    expect(addresses().slice(1)).toEqual([
      "/files/a?semantics=labels",
      "/files/a?image=1",
      "/files/a?image=0",
      "/files/a?image=0&semantics=labels",
    ]);
  });

  it("is still wanted if the server did not answer in that moment", async () => {
    const controller = mounted();
    await openFile(controller, "a", SCAN);
    controller.setMeaning("labels");
    server.last.answer(500);
    await settled();
    expect(controller.status.get()).toEqual({ kind: "problem", problem: "unavailable" });
    void controller.reopen();
    server.last.answer(200);
    await settled();
    expect(server.last.url).toBe("/files/a?semantics=labels");
  });
});

describe("a file that is called like labels", () => {
  /** What the engine makes of it if nobody says what its numbers are, and as labels. */
  const NUMBERS: FileLike = { size: [512, 512, 1], channels: [{}] };
  const LABELS: FileLike = { ...NUMBERS, semantics: "labels" };
  const OBJECTS = contrastLike({ low: 0, high: 200 }, { looksLikeLabels: true });
  const SAID = { ultra: { semantics: "labels" } };
  const GRAY = { ultra: { semantics: "intensity" } };

  /** The server and the engine have answered. What has been seen of the samples is still open. */
  const begin = async (like: FileLike = NUMBERS, facts: object = {}) => {
    server.last.answer(200, facts);
    await settled();
    engine().show(openedLike(like));
    await settled();
  };
  const MASKS = requestFor("a", ["a"], "cells_masks.tif");
  const openMasks = async (controller: LensController, like?: FileLike, facts?: object) => {
    controller.open(MASKS);
    await begin(like, facts);
  };
  /** Somebody goes back to it, and the server says the same as at first. */
  const returnTo = async (controller: LensController, request = MASKS) => {
    await openFile(controller, "between", CELLS);
    controller.open(request);
    server.last.answer(200);
    await settled();
  };
  /** What the engine is asked about the samples, and one answer to it. */
  const asked = () => engine().looks.map(({ isGlance }) => (isGlance ? "glance" : "full"));
  const say = async (contrast: Contrast | null) => {
    engine().looks.splice(0)[0].answer(contrast);
    await settled();
  };
  const isOpen = ({ status }: LensController) => status.get().kind === "open";

  it("opens as labels if its samples look so, and nothing of it is seen before", async () => {
    const controller = mounted();
    await openMasks(controller);
    expect(asked()).toEqual(["glance"]);
    await say(OBJECTS);
    expect(addresses()).toEqual(["/files/a", "/files/a?semantics=labels"]);
    expect(controller.status.get()).toEqual({ kind: "opening" });
    expect(engine().told).toEqual([]);
    expect((await answer(controller, LABELS, SAID)).file.isLabels).toBe(true);
    // It is as if somebody had said so.
    await returnTo(controller);
    expect(addresses().slice(-2)).toEqual(["/files/a", "/files/a?semantics=labels"]);
    await answer(controller, LABELS, SAID);
    expect(engine().documents).toHaveLength(4);
  });

  it("opens in grays if they do not, and what was seen of them is not asked again", async () => {
    const controller = mounted();
    await openMasks(controller);
    await say(contrastLike({ low: 3, high: 90 }));
    const session = sessionOf(controller);
    session.onReport(reportOn(session));
    await settled();
    expect(session.state.get().channels[0].window).toEqual({ low: 3, high: 90 });
    expect(asked()).toEqual([]);
    expect(addresses()).toEqual(["/files/a"]);
  });

  it("stays in grays if as labels only its middle could be seen", async () => {
    const controller = mounted();
    const large: FileLike = { ...NUMBERS, size: [20_000, 20_000, 1] };
    await openMasks(controller, large);
    await say(OBJECTS);
    await begin({ ...large, semantics: "labels", notes: ["levels:averages"] }, SAID);
    engine().show(openedLike(large));
    await settled();
    const session = sessionOf(controller);
    expect(session.file.isLabels).toBe(false);
    // The samples say it all the same, and are not asked again.
    session.onReport(reportOn(session));
    await settled();
    expect(session.windows.findings.get()[0].looksLikeLabels).toBe(true);
    expect(asked()).toEqual([]);
    expect(memory.meanings.size).toBe(0);
  });

  it("is looked at because of any name that it has, and another file is not", async () => {
    const controller = mounted();
    await openFile(controller, "scan", NUMBERS);
    expect(engine().looks).toEqual([]);
    const images = [
      { path: "0", name: "Image" },
      { path: "1", name: "Object Identities" },
      { path: "labels/0", name: null },
    ];
    for (const image of ["1", "labels/0"]) {
      controller.open(requestFor(image));
      await begin({ ...NUMBERS, images }, { image });
      expect(asked()).toEqual(["glance"]);
    }
    await openFile(controller, "first", { ...NUMBERS, images }, { image: "0" });
    expect(engine().looks).toEqual([]);
    controller.open(requestFor("named"));
    server.last.answer(200);
    await settled();
    engine().show({ ...openedLike(NUMBERS), name: "Cell labels" });
    await settled();
    expect(asked()).toEqual(["glance"]);
  });

  it("is known by its first slice, before the server has computed coarser levels", async () => {
    const controller = mounted();
    const stack: FileLike = { ...NUMBERS, size: [512, 512, 40], levels: 3, computedFrom: 1 };
    await openMasks(controller, stack);
    const [, , z] = openedLike(stack).info.initialIndex;
    const sight = { time: 0, level: 0, from: [0, 0, z], to: [512, 512, z + 1] };
    expect(engine().looks).toMatchObject([{ isGlance: true, sight }]);
    await say({ ...OBJECTS, isFinal: false });
    const labels: FileLike = { ...stack, semantics: "labels" };
    expect((await answer(controller, labels, SAID)).file.isLabels).toBe(true);
  });

  it("leaves the middle slice of a volume if that is empty", async () => {
    const controller = mounted();
    const volume: FileLike = { ...NUMBERS, size: [512, 512, 40] };
    await openMasks(controller, volume);
    // It takes no more than a glance to know another one.
    await say({ ...OBJECTS, isFinal: false, middle: [200, 210, 31] });
    const session = await answer(controller, { ...volume, semantics: "labels" }, SAID);
    const empty = reportOn(session);
    empty.viewports[0].channels[0].range = [0, 0];
    session.onReport(empty);
    expect(session.state.get().point[2]).toBe(31);
  });

  describe("is looked at in full before it is shown", () => {
    /** A glance that leaves open what it is. */
    const glimpse = { ...OBJECTS, isFinal: false, looksLikeLabels: null };

    /** The slices are there, and whoever looks for a window begins with that. */
    const arrive = async (controller: LensController) => {
      const session = sessionOf(controller);
      session.onReport(reportOn(session));
      await settled();
      return session;
    };
    const isOnOffer = ({ windows }: LensSession) => windows.findings.get()[0].looksLikeLabels;

    it.each([
      ["has seen too little to tell", glimpse],
      ["has found no difference", null],
    ])("if a glance %s", async (_, contrast) => {
      const controller = mounted();
      await openMasks(controller);
      await say(contrast);
      expect(asked()).toEqual(["full"]);
      expect(isOpen(controller)).toBe(false);
      await say(OBJECTS);
      expect((await answer(controller, LABELS, SAID)).file.isLabels).toBe(true);
    });

    it.each<[string, Partial<Contrast>]>([
      ["looks like labels", { looksLikeLabels: true }],
      ["looks like a picture", { looksLikeLabels: false }],
      ["is black and white", { range: { low: 0, high: 255 } }],
    ])("but not if what a glance has seen %s", async (_, change) => {
      const controller = mounted();
      await openMasks(controller);
      await say({ ...glimpse, ...change });
      expect(asked()).toEqual([]);
      expect(isOpen(controller)).toBe(!change.looksLikeLabels);
    });

    it("and gives its first picture the window for all of it", async () => {
      const controller = mounted();
      await openMasks(controller);
      await say(glimpse);
      await say(contrastLike({ low: 3, high: 90 }));
      const session = sessionOf(controller);
      const report = reportOn(session);
      report.viewports[0].channels[0].pending = 2;
      session.onReport(report);
      await settled();
      expect(session.state.get().channels[0].window).toEqual({ low: 3, high: 90 });
    });

    it("but black and white beside the picture, where labels may still be found", async () => {
      const controller = mounted();
      await openMasks(controller);
      await say({ ...glimpse, range: { low: 0, high: 1 } });
      const session = await arrive(controller);
      expect(asked()).toEqual(["full"]);
      await say(OBJECTS);
      expect(isOnOffer(session)).toBe(true);
    });

    it("once, also if it is empty", async () => {
      const controller = mounted();
      await openMasks(controller);
      await say(null);
      await say(null);
      await arrive(controller);
      expect(asked()).toEqual([]);
    });

    it("again if that fails, beside the picture", async () => {
      const controller = mounted();
      await openMasks(controller);
      await say(glimpse);
      engine().looks.splice(0)[0].fail(new LensDataError("server", "502"));
      await settled();
      await arrive(controller);
      expect(asked()).toEqual(["full"]);
    });

    it("but for 3 s at most, and then goes on beside the picture", async () => {
      const controller = mounted();
      await openMasks(controller);
      await vi.advanceTimersByTimeAsync(2000);
      await say(glimpse);
      await vi.advanceTimersByTimeAsync(999);
      expect(isOpen(controller)).toBe(false);
      await vi.advanceTimersByTimeAsync(1);
      const session = await arrive(controller);
      // It has gone on, and nobody has begun another one.
      expect(asked()).toEqual(["full"]);
      await say(OBJECTS);
      expect(isOnOffer(session)).toBe(true);
      expect(session.file.isLabels).toBe(false);
    });
  });

  it("does not wait for a glance either for more than 3 s", async () => {
    const controller = mounted();
    await openMasks(controller);
    await vi.advanceTimersByTimeAsync(2999);
    expect(isOpen(controller)).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    const session = sessionOf(controller);
    session.onReport(reportOn(session));
    expect(asked()).toEqual(["glance"]);
    await say(contrastLike({ low: 3, high: 90 }));
    expect(session.state.get().channels[0].window).toEqual({ low: 3, high: 90 });
  });

  it.each<[string, () => void]>([
    ["the server fails", () => server.last.answer(503)],
    ["the server has no labels of it", () => server.last.answer(404)],
    ["the server refuses it", () => server.last.answer(422)],
  ])("stays in grays if %s when it is asked for labels", async (_, fail) => {
    const controller = mounted();
    await openMasks(controller);
    await say(OBJECTS);
    fail();
    await settled();
    expect(sessionOf(controller).file.isLabels).toBe(false);
    expect(memory.meanings.size).toBe(0);
    // The engine still has it.
    expect(engine().documents).toHaveLength(1);
  });

  it("stays in grays if the engine cannot open it as labels", async () => {
    const controller = mounted();
    await openMasks(controller);
    await say(OBJECTS);
    server.last.answer(200, SAID);
    await settled();
    engine().refuse(new LensRefusedError("not such labels"));
    await settled();
    engine().show(openedLike(NUMBERS));
    await settled();
    expect(sessionOf(controller).file.isLabels).toBe(false);
    expect(engine().documents.map(({ text }) => text)).toEqual(["{}", JSON.stringify(SAID), "{}"]);
    expect(memory.meanings.size).toBe(0);
  });

  it("stays in grays once somebody has gone back to them", async () => {
    const controller = mounted();
    await openMasks(controller);
    await say(OBJECTS);
    await answer(controller, LABELS, SAID);
    controller.setMeaning("intensity");
    const { file } = await answer(controller, NUMBERS, GRAY);
    // Nobody offers them labels.
    expect(file.mayBeLabels).toBe(false);
    await returnTo(controller);
    expect(server.last.url).toBe("/files/a?semantics=intensity");
    expect((await answer(controller, NUMBERS, GRAY)).file.isLabels).toBe(false);
  });

  it("stays as somebody has seen it, also if it could not be looked at then", async () => {
    const controller = mounted();
    await openMasks(controller);
    engine().looks[0].fail(new LensDataError("server", "502"));
    await settled();
    expect(sessionOf(controller).file.isLabels).toBe(false);
    await openFile(controller, "b", CELLS);
    await openMasks(controller);
    expect(asked()).toEqual([]);
    expect(isOpen(controller)).toBe(true);
  });

  it.each([
    ["the file says what its numbers are", GRAY],
    ["a threshold is saved with it", withMasks([savedMask(1310)])],
  ])("is not looked at if %s", async (_, facts) => {
    const controller = mounted();
    await openMasks(controller, NUMBERS, facts);
    expect(asked()).toEqual([]);
    expect(isOpen(controller)).toBe(true);
  });

  it("is shown in grays among files that somebody wants to see so, with one contrast", async () => {
    const controller = mounted();
    const nameless = (key: string) => requestFor(key, ["a", "b", "c"], "masks.tif");
    controller.open(nameless("a"));
    await begin();
    await say(OBJECTS);
    await answer(controller, LABELS, SAID);
    controller.setMeaning("intensity");
    await answer(controller, NUMBERS, GRAY);
    // Each file is judged by itself, as long as they have nothing in common.
    controller.open(nameless("b"));
    await begin();
    expect(asked()).toEqual(["glance"]);
    await returnTo(controller, nameless("a"));
    await answer(controller, NUMBERS, GRAY);
    controller.setCommon(true);
    controller.open(nameless("c"));
    await begin();
    expect(asked()).toEqual([]);
    expect(isOpen(controller)).toBe(true);
  });

  it.each([
    ["it was looked at", 0],
    ["the server was asked for its labels", 1],
    ["the engine opened them", 2],
  ])("is not shown any more if it was left while %s", async (_, steps) => {
    const controller = mounted();
    await openMasks(controller);
    if (steps > 0) await say(OBJECTS);
    if (steps > 1) server.last.answer(200, SAID);
    await settled();
    controller.open(requestFor("b"));
    await settled();
    expect(controller.status.get()).toEqual({ kind: "opening" });
    expect(server.last.url).toBe("/files/b");
    expect(memory.meanings.size).toBe(0);
    expect((await answer(controller, CELLS)).file.size).toEqual(CELLS.size);
  });

  describe("while the server still unpacks it", () => {
    const facts = { ultra: { preparing: { progress: 0.3, times: 2 } } };
    const SERIES: FileLike = { ...NUMBERS, times: 5 };

    it.each([
      ["has seen too little", { ...OBJECTS, isFinal: false, looksLikeLabels: null }],
      ["has found nothing", null],
    ])("does not wait for a full look if a glance %s", async (_, contrast) => {
      const controller = mounted();
      await openMasks(controller, SERIES, facts);
      await say(contrast);
      expect(isOpen(controller)).toBe(true);
      expect(asked()).toEqual([]);
    });

    it("is asked for as labels from then on, if a glance has shown that", async () => {
      const controller = mounted();
      await openMasks(controller, SERIES, facts);
      await say({ ...OBJECTS, isFinal: false });
      await answer(controller, { ...SERIES, semantics: "labels" }, facts);
      await vi.advanceTimersByTimeAsync(1000);
      const labels = "/files/a?semantics=labels";
      expect(addresses()).toEqual(["/files/a", labels, labels]);
    });
  });

  it.each([
    ["is still on the stage", 249, true],
    ["is gone if that takes too long", 250, false],
  ])("follows another one of the same store, which %s", async (_, ms, keepsPicture) => {
    const controller = mounted();
    const images = ["0", "1"].map((path) => ({ path, name: path === "1" ? "Labels" : null }));
    await openFile(controller, "a", { ...SCAN, images }, { image: "0" });
    controller.openPicture("1");
    await begin({ ...NUMBERS, images }, { image: "1" });
    await vi.advanceTimersByTimeAsync(ms);
    await say(OBJECTS);
    await begin({ ...LABELS, images }, { image: "1", ...SAID });
    expect(engine().documents).toHaveLength(3);
    expect(engine().keepsPicture).toBe(keepsPicture);
  });
});

describe("the engine", () => {
  it("is the same when the viewer is put on the page twice in a row, as React does", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    controller.detach();
    controller.attach(host);
    controller.open(requestFor("a"));
    await answer(controller, SCAN);
    expect(StandInEngine.all).toHaveLength(1);
    expect(host.children).toHaveLength(1);
    controller.detach();
    expect(host.children).toHaveLength(0);
  });

  it("is replaced if it stops while a file is opened and somebody tries again", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(200);
    await settled();
    engine().giveUp("unstable");
    await settled();
    expect(controller.status.get()).toEqual({ kind: "problem", problem: "unstable" });
    void controller.reopen();
    await answer(controller, SCAN);
    expect(StandInEngine.all).toHaveLength(2);
    expect(host.children).toHaveLength(1);
  });

  it("is replaced if it has stopped and another file is chosen", async () => {
    const controller = mounted();
    const session = await openFile(controller, "a", SCAN);
    session.apply(setSlice(2, 7));
    engine().giveUp("download");
    expect(controller.status.get()).toEqual({ kind: "problem", problem: "download" });
    await openFile(controller, "b", CELLS);
    expect(StandInEngine.all).toHaveLength(2);
    // What was set for the file that was open then is not lost.
    expect((await openFile(controller, "a", SCAN)).state.get().point[2]).toBe(7);
  });

  describe("whose own files are missing", () => {
    const reload = vi.fn();
    const missing = (controller: LensController) => {
      engine().giveUp("download");
      expect(controller.status.get()).toEqual({ kind: "problem", problem: "download" });
    };
    beforeEach(() => {
      reload.mockClear();
      window.sessionStorage.clear();
      vi.stubGlobal("location", { ...window.location, reload });
    });

    /** Tries again, where that asks first whether the page would come. */
    const tryAgain = async (controller: LensController, status = 200) => {
      const { length } = server.requests;
      void controller.reopen();
      expect(addresses().slice(length)).toEqual([window.location.href]);
      server.last.answer(status);
      await settled();
    };

    it("is started again, and if that does not help, the page is loaded again, but once", async () => {
      const controller = mounted();
      controller.open(requestFor("a"));
      missing(controller);
      void controller.reopen();
      expect(addresses()).toEqual(["/files/a", "/files/a"]);
      missing(controller);
      await tryAgain(controller);
      expect(reload).toHaveBeenCalledOnce();
      expect(StandInEngine.all).toHaveLength(2);
      // The new page would do the same.
      await tryAgain(controller);
      expect(reload).toHaveBeenCalledOnce();
      expect(StandInEngine.all).toHaveLength(3);
    });

    it("is started again each time as long as it has drawn something in between", async () => {
      const controller = mounted();
      controller.open(requestFor("a"));
      for (let time = 1; time < 4; time += 1) {
        const session = await answer(controller, SCAN);
        engine().events.onReport(reportOn(session));
        missing(controller);
        void controller.reopen();
      }
      expect(StandInEngine.all).toHaveLength(4);
      // Until it draws, nobody knows whether they are all there.
      await answer(controller, SCAN);
      missing(controller);
      await tryAgain(controller);
      expect(reload).toHaveBeenCalledOnce();
    });

    it("does not take the page away while the server could not send another", async () => {
      const controller = mounted();
      controller.open(requestFor("a"));
      missing(controller);
      void controller.reopen();
      missing(controller);
      await tryAgain(controller, 502);
      expect(StandInEngine.all).toHaveLength(3);
      missing(controller);
      // There is no answer at all. A page that the browser has kept would be none either.
      const fetching = vi.fn(() => Promise.reject(new TypeError("Failed to fetch")));
      vi.stubGlobal("fetch", fetching);
      void controller.reopen();
      await settled();
      expect(fetching).toHaveBeenCalledWith(
        window.location.href,
        expect.objectContaining({ cache: "no-store" }),
      );
      expect(StandInEngine.all).toHaveLength(4);
      expect(reload).not.toHaveBeenCalled();
    });

    it.each<[string, (url: string, how: RequestInit) => Promise<Partial<Response>>]>([
      [
        "it leads to another host, where one signs in",
        // A browser follows only to hosts that allow it, and else says that there was no answer.
        async (_, { redirect }) => {
          if (redirect !== "manual") throw new TypeError("Failed to fetch");
          return { ok: false, type: "opaqueredirect" };
        },
      ],
      [
        "the server knows no HEAD",
        async (_, { method = "GET" }) => ({ ok: method === "GET", type: "basic" }),
      ],
    ])("loads the page again also if %s", async (_, fetching) => {
      const controller = mounted();
      controller.open(requestFor("a"));
      missing(controller);
      void controller.reopen();
      missing(controller);
      vi.stubGlobal("fetch", fetching);
      void controller.reopen();
      await settled();
      expect(reload).toHaveBeenCalledOnce();
    });

    it("does not take it away from somebody who has chosen another file meanwhile", async () => {
      const controller = mounted();
      controller.open(requestFor("a"));
      missing(controller);
      void controller.reopen();
      missing(controller);
      void controller.reopen();
      const question = server.last;
      controller.open(requestFor("b"));
      question.answer(200);
      await settled();
      expect(reload).not.toHaveBeenCalled();
      await answer(controller, CELLS);
      expect(addresses().slice(-1)).toEqual(["/files/b"]);
    });
  });

  it("knows the size of the stage and the side of the patient from the beginning", async () => {
    setPreferences({ convention: "radiological" });
    const controller = mounted();
    await openFile(controller, "a", SCAN);
    const views = () => engine().told.flatMap(({ view }): View[] => (view ? [view] : []));
    expect(engine().told[0].stage?.size).toEqual(SURFACE.device);
    expect(views()[0].convention).toBe("radiological");
    setPreferences({ convention: "neurological" });
    vi.advanceTimersByTime(20);
    expect(views()[1].convention).toBe("neurological");
  });

  it("is told nothing before the stage has a size, and then everything", async () => {
    stage.size = HIDDEN;
    const controller = mounted();
    const session = await openFile(controller, "a", SCAN);
    session.apply(setSlice(2, 7));
    vi.advanceTimersByTime(100);
    expect(engine().told).toEqual([]);
    stage.tell(HIDDEN);
    vi.advanceTimersByTime(100);
    expect(engine().told).toEqual([]);
    stage.tell(SURFACE);
    expect(engine().told.map((told) => Object.keys(told)[0])).toEqual(["stage", "view"]);
    expect(engine().told[1].view?.focus[2]).toBe(7);
  });

  it("hears only of the size that the stage has beside the panel of the file", async () => {
    const controller = mounted();
    // The interface makes room for the panel when it hears of the file.
    const narrow: Surface = { ...SURFACE, width: 300, device: [600, SURFACE.device[1]] };
    controller.status.subscribe(() => {
      stage.size = controller.status.get().kind === "open" ? narrow : SURFACE;
    });
    await openFile(controller, "a", SCAN);
    const sizes = engine().told.flatMap(({ stage: told }) => (told ? [told.size] : []));
    expect(sizes).toEqual([narrow.device]);
  });

  it("does not take the size of one stage for that of the next", async () => {
    const controller = mounted();
    controller.detach();
    stage.size = HIDDEN;
    controller.attach(host);
    await openFile(controller, "a", SCAN);
    expect(engine().told).toEqual([]);
  });
});

describe("what goes wrong", () => {
  it.each([
    [401, "signed-out"],
    [403, "not-found"],
    [404, "not-found"],
    [500, "unavailable"],
  ])("says for an answer %i why there is no picture: %s", async (status, problem) => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(status);
    await settled();
    expect(controller.status.get()).toEqual({ kind: "problem", problem });
  });

  it.each([
    [415, undefined, false],
    [422, undefined, false],
    [422, { reason: "truncated" }, true],
    // The server is one of an older version, which has only the other viewer.
    [404, {}, false],
  ])("leaves a file to the other viewer after an answer %i", async (status, content, isDamaged) => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(status, content);
    await settled();
    expect(controller.status.get()).toEqual({ kind: "refused", isDamaged });
  });

  it("leaves a file to the other viewer if the engine cannot show it", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(200);
    await settled();
    engine().refuse(new LensRefusedError("not such a file"));
    await settled();
    expect(controller.status.get()).toEqual({ kind: "refused", isDamaged: false });
  });

  it("leaves every file to the other viewer without a GPU, also if that is known late", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    engine().giveUp("no-gpu");
    expect(controller.status.get()).toEqual({ kind: "refused", isDamaged: false });
    await openFile(controller, "a", SCAN);
    engine().giveUp("no-gpu");
    expect(controller.status.get()).toEqual({ kind: "refused", isDamaged: false });
  });

  it("says so if the browser takes the GPU away while a picture is shown", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    engine().start();
    await answer(controller, SCAN);
    engine().giveUp("no-gpu");
    expect(controller.status.get()).toEqual({ kind: "problem", problem: "unstable" });
  });

  it("tells a file that it cannot show from a browser in which it can show none", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(415);
    await settled();
    expect(controller.hasNoGpu).toBe(false);
    controller.open(requestFor("b"));
    engine().giveUp("no-gpu");
    expect(controller.hasNoGpu).toBe(true);
  });

  it("says how far the server is while it prepares a file", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(202, { progress: 0.42 });
    await settled();
    expect(controller.status.get()).toEqual({ kind: "opening", preparing: { progress: 0.42 } });
    await vi.advanceTimersByTimeAsync(1000);
    server.last.answer(202);
    await settled();
    expect(controller.status.get()).toEqual({ kind: "opening", preparing: { progress: null } });
    await vi.advanceTimersByTimeAsync(1000);
    await answer(controller, SCAN);
  });

  describe("while the server still unpacks the file that is shown", () => {
    const facts = (progress: number) => ({ ultra: { preparing: { progress, times: 2 } } });
    const words = (session: LensSession) => session.notices.notice.get()?.text ?? null;
    const second = () => vi.advanceTimersByTimeAsync(1000);
    /** The first time points of a series are there. */
    const openEarly = async () => {
      const controller = mounted();
      const session = await openFile(controller, "a", CELLS, facts(0.3));
      session.onReport(reportOn(session));
      return { controller, session };
    };

    it("asks every second how far it is, and stops when it is done", async () => {
      const { controller, session } = await openEarly();
      await vi.advanceTimersByTimeAsync(999);
      expect(server.requests).toHaveLength(1);
      expect(words(session)).toBeNull();
      await vi.advanceTimersByTimeAsync(1);
      server.last.answer(200, facts(0.42));
      await settled();
      expect(words(session)).toBe("Preparing this file · 42%");
      await second();
      server.last.answer(200);
      await settled();
      expect(words(session)).toBeNull();
      // What the engine has given up meanwhile is there now.
      expect(engine().told).toContainEqual({ retry: true });
      await vi.advanceTimersByTimeAsync(20_000);
      expect(addresses()).toEqual(["/files/a", "/files/a", "/files/a"]);
      expect(sessionOf(controller)).toBe(session);
    });

    it("shows nothing of it any more if it turns out to be damaged", async () => {
      const { controller } = await openEarly();
      const close = vi.spyOn(engine(), "close");
      await second();
      server.last.answer(422, { error: "lens_unreadable", reason: "damaged" });
      await settled();
      expect(close).toHaveBeenCalled();
      expect(controller.status.get()).toEqual({ kind: "refused", isDamaged: true });
      await vi.advanceTimersByTimeAsync(20_000);
      expect(server.requests).toHaveLength(2);
    });

    it("keeps the picture when the server is started again", async () => {
      const { controller, session } = await openEarly();
      await second();
      server.last.answer(503);
      await settled();
      await second();
      server.last.answer(202, { progress: 0.01 });
      await settled();
      expect(words(session)).toBe("Preparing this file · 1%");
      await second();
      server.last.answer(200);
      await settled();
      expect(words(session)).toBeNull();
      expect(sessionOf(controller)).toBe(session);
    });

    it("asks no more once another file is open", async () => {
      const { controller } = await openEarly();
      await openFile(controller, "b", SCAN);
      await vi.advanceTimersByTimeAsync(20_000);
      expect(addresses()).toEqual(["/files/a", "/files/b"]);
    });

    it("asks about what somebody has said that its numbers are", async () => {
      const { controller } = await openEarly();
      controller.setMeaning("labels");
      await answer(controller, CELLS, facts(0.4));
      await second();
      expect(addresses().slice(1)).toEqual(["/files/a?semantics=labels", "/files/a?semantics=labels"]);
    });
  });

  it("does not say of a file how far the server is with the one before", async () => {
    ignoreAborts();
    const controller = mounted();
    controller.open(requestFor("a"));
    controller.open(requestFor("b"));
    server.requests[0].answer(202, { progress: 0.42 });
    await settled();
    expect(controller.status.get()).toEqual({ kind: "opening" });
  });

  it("offers another try if something else answers in the place of the server", async () => {
    vi.stubGlobal("fetch", () => Promise.resolve(new Response("<h1>Welcome to this network</h1>")));
    const controller = mounted();
    controller.open(requestFor("a"));
    await settled();
    expect(controller.status.get()).toEqual({ kind: "problem", problem: "unavailable" });
  });

  it("does not ask the server about a file that it prepares after that was left", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(202);
    await settled();
    controller.open(requestFor("b"));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(addresses()).toEqual(["/files/a", "/files/b"]);
    expect(controller.status.get()).toEqual({ kind: "opening" });
  });
});

describe("a session that has ended", () => {
  const hide = (isHidden: boolean) => {
    vi.spyOn(document, "hidden", "get").mockReturnValue(isHidden);
    document.dispatchEvent(new Event("visibilitychange"));
  };

  it("opens the file once somebody comes back to the page", async () => {
    const controller = mounted();
    controller.open(requestFor("a"));
    server.last.answer(401);
    await settled();
    window.dispatchEvent(new Event("focus"));
    expect(controller.status.get()).toEqual({ kind: "opening" });
    await answer(controller, SCAN);
  });

  it("loads the rest of an open file, and nothing that was set is lost", async () => {
    const controller = mounted();
    const session = await openFile(controller, "a", SCAN);
    session.apply(setSlice(2, 7));
    vi.advanceTimersByTime(20);
    session.onReport(reportOn(session, { problem: "signed-out" }));
    engine().told = [];
    window.dispatchEvent(new Event("focus"));
    expect(engine().told).toEqual([{ retry: true }]);
    expect(sessionOf(controller)).toBe(session);
    expect(session.state.get().point[2]).toBe(7);
  });

  it("also notices on a phone that somebody comes back", async () => {
    const controller = mounted();
    const session = await openFile(controller, "a", SCAN);
    vi.advanceTimersByTime(20);
    session.onReport(reportOn(session, { problem: "signed-out" }));
    engine().told = [];
    hide(true);
    expect(engine().told).toEqual([]);
    hide(false);
    expect(engine().told).toEqual([{ retry: true }]);
  });

  it("reads a value again that could not be read, also if the picture is complete", async () => {
    const controller = mounted();
    const session = await openFile(controller, "a", SCAN);
    vi.advanceTimersByTime(20);
    session.onReport(reportOn(session));
    const ended = new LensDataError("signed-out", "401");
    const probe = vi.spyOn(engine(), "probe").mockRejectedValue(ended);
    session.setFocus(2, true);
    await settled();
    expect(session.notices.notice.get()?.text).toBe("Your session has ended");
    const value = { code: "37", physical: 37 };
    probe.mockResolvedValue([value] as never);
    window.dispatchEvent(new Event("focus"));
    await settled();
    expect(session.notices.notice.get()).toBeNull();
    expect(session.readings.reading.get()?.values).toEqual([{ channel: 0, value }]);
  });

  it("does not bother a file that is complete", async () => {
    const controller = mounted();
    const session = await openFile(controller, "a", SCAN);
    vi.advanceTimersByTime(20);
    session.onReport(reportOn(session));
    engine().told = [];
    window.dispatchEvent(new Event("focus"));
    expect(engine().told).toEqual([]);
    expect(sessionOf(controller)).toBe(session);
  });
});

it("leaves neither timers nor listeners behind", async () => {
  const listening = new Set<unknown>();
  for (const target of [window, document] as EventTarget[]) {
    const { addEventListener: add, removeEventListener: remove } = target;
    vi.spyOn(target, "addEventListener").mockImplementation((type, listener, options) => {
      listening.add(listener);
      const signal = typeof options === "object" ? options.signal : undefined;
      signal?.addEventListener("abort", () => listening.delete(listener));
      add.call(target, type, listener, options);
    });
    vi.spyOn(target, "removeEventListener").mockImplementation((type, listener, options) => {
      listening.delete(listener);
      remove.call(target, type, listener, options);
    });
  }
  const controller = mounted();
  for (const key of ["a", "b"]) {
    const session = await openFile(controller, key, SCAN);
    session.windows.wantLine(true);
    session.setPointer([386, 398]);
    session.onReport(reportOn(session));
  }
  expect(listening.size).toBeGreaterThan(0);
  controller.detach();
  expect(listening.size).toBe(0);
  // Only the engine waits for another viewer.
  expect(vi.getTimerCount()).toBe(1);
  vi.advanceTimersByTime(60_000);
  expect(vi.getTimerCount()).toBe(0);
  expect(engine().isOver).toBe(true);
});

describe("the masks of a file", () => {
  const lookOf = (session: LensSession) => session.state.get().channels[0];

  it("are seen when it is opened, and again as somebody has left them", async () => {
    const controller = mounted();
    const session = await openFile(controller, "scan", SCAN, withMasks([savedMask(1310)]));
    expect(lookOf(session)).toMatchObject({ isMask: true, threshold: "saved" });
    session.apply(leaveMask(0));
    await openFile(controller, "cells", CELLS);
    const again = await openFile(controller, "scan", SCAN, withMasks([savedMask(1310)]));
    expect(lookOf(again).isMask).toBe(false);
  });

  it("are asked for again, for the same picture, if somebody else was faster", async () => {
    const controller = mounted();
    const saveMasks = vi.fn().mockRejectedValue(Object.assign(new Error(""), { status: 409 }));
    controller.open({ ...requestFor("scan"), saveMasks });
    const images = [{ path: "0" }, { path: "1" }] as FileLike["images"];
    const facts = withMasks([savedMask(1310)], { image: "1" });
    const session = await answer(controller, { ...SCAN, images }, facts);
    session.apply(setThreshold(0, 500));
    const done = session.masks.save(0);
    await settled();
    // It is not the first picture of the file, and what is saved says so.
    expect(Object.keys(saveMasks.mock.calls[0][0].selections)).toEqual(["c0:t0:1"]);
    expect(server.last.url).toBe("/files/scan?image=1");
    server.last.answer(200, withMasks([savedMask(900, { revision: 2 })], { image: "1" }));
    expect(await done).toBe(false);
    const saved = savedValue(session.file, session.state.get(), 0);
    expect(saved).toEqual({ value: 900, isInUse: false });
    expect(session.masks.saving.get()?.kind).toBe("overtaken");
  });

  it("are not saved into a file that was replaced. Then it has to be opened again", async () => {
    const controller = mounted();
    const saveMasks = vi.fn().mockRejectedValue(Object.assign(new Error(""), { status: 400 }));
    controller.open({ ...requestFor("scan"), saveMasks });
    const session = await answer(controller, SCAN, withMasks([savedMask(1310)]));
    session.apply(setThreshold(0, 500));
    const done = session.masks.save(0);
    await settled();
    server.last.answer(200, withMasks([], { store: "store/2/" }));
    await done;
    session.onReport(reportOn(session));
    expect(session.notices.notice.get()?.text).toBe("This view is out of date");
  });

  it("have no place where the server says nothing about them", async () => {
    const controller = mounted();
    controller.open({ ...requestFor("scan"), saveMasks: vi.fn() });
    expect((await answer(controller, SCAN)).masks.store).toBeNull();
  });
});
