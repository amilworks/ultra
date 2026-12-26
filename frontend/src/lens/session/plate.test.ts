import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Contrast, DisplayWindow, Report, Vec3 } from "../engine/protocol";
import { DEEP_PHOTO } from "../examples";
import { leaveMask, savedValue, setThreshold } from "../model/mask";
import type { Plate } from "../model/plate";
import type { SavedMask } from "../model/savedMasks";
import { setLook, setMeasuring, setSlice, setWindow } from "../model/state";
import {
  contrastLike,
  openedLike,
  reportOn,
  savedMask,
  SHA,
  SURFACE,
  type FileLike,
} from "../testing";
import { LensController, type FileRequest } from "./controller";
import { createMemory } from "./memory";
import type { LensSession } from "./session";
import { StandInEngine, StandInServer } from "./standIns";

vi.mock("../engine/client", async (original) => ({
  ...(await original<object>()),
  LensEngine: (await import("./standIns")).StandInEngine,
}));
vi.mock("./surface", () => ({
  followSurface: (_: HTMLElement, tell: (surface: typeof SURFACE) => void) => {
    const measure = () => tell(SURFACE);
    measure();
    return { measure, stop: () => {} };
  },
}));

const STAINS: FileLike = { size: [512, 512, 1], channels: [{ name: "DAPI" }, { name: "GFP" }] };
/** The same wells once they were stained again. */
const NEXT_STAINS: FileLike = {
  ...STAINS,
  channels: [{ name: "CD45" }, { name: " CD8" }, { name: "Ki67" }],
};
const fieldsOf = (well: string): Plate => ({
  rows: ["A", "B"],
  columns: ["1", "2", "3"],
  wells: ["A/1", "A/2", "B/3"],
  fields: [{ path: `${well}/0` }, { path: `${well}/1` }],
});
const NOTHING = null as unknown as Contrast;

let server: StandInServer;
let controller: LensController;
/** What a look at the samples finds in each picture. */
let found: Record<string, DisplayWindow | null>;
/** What is saved with the plate. */
let saved: SavedMask[];

const settled = () => vi.advanceTimersByTimeAsync(0);
const engine = () => StandInEngine.all[StandInEngine.all.length - 1];
const session = (): LensSession => {
  const status = controller.status.get();
  if (status.kind !== "open") throw new Error(`it is not open: ${JSON.stringify(status)}`);
  return status.session;
};
const windows = () => session().state.get().channels.map(({ window }) => window);

/** What the server, the engine and the samples say when all goes well. */
const answer = async (path: string, like: FileLike = STAINS) => {
  const [row, column] = path.split("/");
  const plate = path ? fieldsOf(`${row}/${column}`) : undefined;
  const masks = { source_sha256: SHA, may_save: true, saved };
  server.last.answer(200, { image: path, store: "v1", ultra: { plate, masks } });
  await settled();
  const window = found[path] ?? null;
  const contrast = window ? contrastLike(window) : NOTHING;
  engine().contrast = (() => Promise.resolve(contrast)) as never;
  engine().show(openedLike(like));
  await vi.advanceTimersByTimeAsync(250);
  await see(window ? [window.low, window.high] : [7, 7]);
};
/** These are the smallest and the largest sample in sight. */
const see = async (range: [number, number]) => {
  const report = reportOn(session());
  const viewports = report.viewports.map((viewport) => ({
    ...viewport,
    channels: viewport.channels.map((channel) => ({ ...channel, range })),
  }));
  engine().events.onReport({ ...report, viewports });
  await vi.advanceTimersByTimeAsync(200);
};
const go = async (path: string, like?: FileLike) => {
  controller.openPicture(path);
  await answer(path, like);
};

const requestFor = (key: string, row = [key]): FileRequest => ({
  key,
  name: "plate.zarr",
  row,
  url: `/files/${key}`,
  headers: {},
});
const open = async (key: string, path: string, like?: FileLike) => {
  controller.open(requestFor(key, ["plate", "other"]));
  await answer(path, like);
};

beforeEach(async () => {
  vi.useFakeTimers();
  server = new StandInServer();
  vi.stubGlobal("fetch", server.fetch);
  vi.spyOn(console, "warn").mockImplementation(() => {});
  found = {
    "A/1/0": { low: 0, high: 100 },
    "A/2/0": { low: 50, high: 400 },
    "B/3/0": { low: 20, high: 90 },
  };
  saved = [];
  controller = new LensController(createMemory());
  controller.attach(document.createElement("div"));
  await open("plate", "A/1/0");
});
afterEach(() => {
  controller.detach();
  vi.runAllTimers();
  StandInEngine.all.length = 0;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("the contrast of a plate", () => {
  it("holds what every well that was open would have by itself", async () => {
    expect(windows()).toEqual(Array(2).fill({ low: 0, high: 100 }));
    await go("A/2/0");
    expect(windows()).toEqual(Array(2).fill({ low: 0, high: 400 }));
    await go("B/3/0");
    expect(windows()).toEqual(Array(2).fill({ low: 0, high: 400 }));
    expect(session().windows.findings.get()[0].auto).toEqual({ low: 20, high: 90 });
    await go("A/1/0");
    expect(windows()).toEqual(Array(2).fill({ low: 0, high: 400 }));
  });

  it("is not changed by a well without any difference", async () => {
    found["A/2/0"] = null;
    await go("A/2/0");
    expect(windows()).toEqual(Array(2).fill({ low: 0, high: 100 }));
  });

  it("is the one that somebody has chosen, until they go back to the common one", async () => {
    session().apply(setWindow(1, { low: 5, high: 6 }));
    await go("A/2/0");
    expect(windows()).toEqual([{ low: 0, high: 400 }, { low: 5, high: 6 }]);
    // Nobody has looked for a window of this channel in this well yet.
    expect(session().windows.findings.get()[1].wells).toEqual({ low: 0, high: 100 });
    session().windows.followWells(1);
    await settled();
    expect(windows()).toEqual(Array(2).fill({ low: 0, high: 400 }));
    found["B/3/0"] = { low: 0, high: 900 };
    await go("B/3/0");
    expect(windows()).toEqual(Array(2).fill({ low: 0, high: 900 }));
  });

  describe("where the file names windows", () => {
    const named = (low: number, high: number): FileLike => ({
      ...STAINS,
      channels: [{ name: "Named", window: { low, high } }],
    });

    it("begins with that of the file", async () => {
      await go("A/2/0", named(10, 20));
      expect(windows()).toEqual([{ low: 10, high: 20 }]);
      await go("B/3/0", named(5, 15));
      expect(windows()).toEqual([{ low: 5, high: 20 }]);
    });

    it("is still that one after somebody has looked for another", async () => {
      await go("A/2/0", named(10, 20));
      await session().windows.setAuto(0);
      expect(windows()).toEqual([{ low: 50, high: 400 }]);
      session().windows.followWells(0);
      await settled();
      expect(windows()).toEqual([{ low: 10, high: 20 }]);
      session().apply(setWindow(0, { low: 1, high: 2 }));
      await go("B/3/0", named(5, 15));
      expect(windows()).toEqual([{ low: 1, high: 2 }]);
      session().windows.followWells(0);
      expect(session().state.get().channels[0].isProvisional).toBe(false);
      await settled();
      expect(windows()).toEqual([{ low: 5, high: 20 }]);
    });
  });

  it("is one for all colors of a picture, also in a well that was open before", async () => {
    const all = (low: number, high: number) => Array(3).fill({ low, high });
    await go("A/2/0", DEEP_PHOTO);
    expect(windows()).toEqual(all(50, 400));
    await go("B/3/0", DEEP_PHOTO);
    expect(windows()).toEqual(all(20, 400));
    await go("A/2/0", DEEP_PHOTO);
    expect(windows()).toEqual(all(20, 400));
  });

  it("is that of all files while they have one in common, and its own again afterwards", async () => {
    const all = (low: number, high: number) => Array(2).fill({ low, high });
    found = { ...found, "B/3/0": null, "": { low: 10, high: 20 } };
    await go("B/3/0");
    await open("other", "");
    controller.setCommon(true);
    await open("plate", "B/3/0");
    // A well without any difference does not follow what comes into sight.
    await see([7, 60]);
    expect(windows()).toEqual(all(10, 20));
    // Nor does the window grow with a brighter one, so that this looks brighter.
    await go("A/2/0");
    expect(windows()).toEqual(all(10, 20));
    await open("other", "");
    controller.setCommon(false);
    await open("plate", "A/2/0");
    expect(windows()).toEqual(all(0, 400));
  });

  it("is compared with other files only, however many of its wells were open", async () => {
    controller.setCommon(true);
    await go("A/2/0");
    await open("other", "", { ...STAINS, channels: [{ name: "Texas Red" }] });
    await open("plate", "A/1/0");
    expect(controller.common.get().alone).toEqual([0, 1]);
  });
});

describe("the look of a plate", () => {
  it("goes from well to well, and what was measured stays behind", async () => {
    session().apply(setLook(0, { gamma: 2 }));
    session().apply(setMeasuring(true));
    await go("A/2/0");
    const { channels, isMeasuring, line } = session().state.get();
    expect(channels.map(({ gamma }) => gamma)).toEqual([2, 1]);
    expect([isMeasuring, line]).toEqual([true, null]);
  });

  it("is another one for pictures with other channels, and comes back with them", async () => {
    session().apply(setLook(0, { gamma: 2 }));
    await go("A/2/0", { ...STAINS, channels: [{ name: "Texas Red" }] });
    expect(session().state.get().channels.map(({ gamma }) => gamma)).toEqual([1]);
    await go("B/3/0");
    expect(session().state.get().channels.map(({ gamma }) => gamma)).toEqual([2, 1]);
  });

  it("comes back after more wells than are remembered, and so do other files", async () => {
    await open("other", "");
    session().apply(setLook(0, { gamma: 3 }));
    await open("plate", "A/1/0");
    session().apply(setLook(0, { gamma: 2 }));
    for (let n = 1; n <= 201; n += 1) await go(`A/${n}/0`);
    expect(session().state.get().channels[0].gamma).toBe(2);
    await open("other", "");
    expect(session().state.get().channels[0].gamma).toBe(3);
  });

  it("keeps the place, wherever the stage of the microscope was", async () => {
    const stack = (origin: Vec3): FileLike => ({
      ...STAINS,
      size: [64, 64, 20],
      indexToWorld: [1, 0, 0, 0, 1, 0, 0, 0, 1, ...origin],
    });
    await go("A/2/0", stack([0, 0, 0]));
    session().apply(setSlice(2, 7));
    await go("B/3/0", stack([9000, 500, 0]));
    expect(session().state.get().point[2]).toBe(7);
  });
});

describe("a mask in a plate", () => {
  const look = () => session().state.get().channels[0];
  const stored = () => savedValue(session().file, session().state.get(), 0);

  it("goes along to the next well with its threshold, also while nobody sees it", async () => {
    session().apply(setThreshold(0, 50));
    await go("A/2/0");
    expect(look()).toMatchObject({ isMask: true, threshold: 50 });
    session().apply(leaveMask(0));
    await go("B/3/0");
    expect(look()).toMatchObject({ isMask: false, threshold: 50 });
  });

  it("is seen by everybody in all wells, wherever it was saved", async () => {
    saved = [savedMask(260, { field: "B/3/0", name: "DAPI" })];
    await open("screen", "A/2/0");
    expect([look().isMask, stored()]).toEqual([true, { value: 260, isInUse: true }]);
    await go("B/3/0");
    expect([look().isMask, stored()]).toEqual([true, { value: 260, isInUse: true }]);
    // Somebody takes it away meanwhile.
    saved = [];
    await go("A/1/0");
    expect([look().isMask, stored()]).toEqual([false, null]);
  });

  it("belongs to one staining, and leaves the channels of the others as they are", async () => {
    const saveMasks = vi.fn().mockRejectedValue({ status: 409 });
    saved = [savedMask(260, { field: "B/3/0", name: "DAPI" })];
    controller.open({ ...requestFor("own"), saveMasks });
    await answer("A/2/0");
    await go("A/2/1", NEXT_STAINS);
    expect([look().isMask, stored()]).toEqual([false, null]);
    // Its own is saved beside that of the other one. It is still not taken for this one afterwards.
    const otsu = { code: 41, samples: 9, planes: [0], isExact: true, isUsual: true };
    engine().otsu = (() => Promise.resolve(otsu)) as never;
    session().apply(setThreshold(0, 900));
    const done = session().masks.save(0);
    await settled();
    server.last.answer(200, { image: "A/2/1", store: "v1", ultra: { masks: { saved } } });
    expect(await done).toBe(false);
    expect(Object.keys(saveMasks.mock.calls[0][0].selections)).toEqual(["c0:t0:CD45"]);
    expect([look().threshold, stored()]).toEqual([900, null]);
    await go("A/2/0");
    expect([look().isMask, stored()]).toEqual([true, { value: 260, isInUse: true }]);
  });

  it("is saved for the plate, and says in which field Otsu's threshold was found", async () => {
    const saveMasks = vi.fn().mockResolvedValue(undefined);
    saved = [savedMask(260, { field: "B/3/0", name: "DAPI" })];
    controller.open({ ...requestFor("own"), saveMasks });
    await answer("A/1/0");
    // That of another field is not Otsu's threshold of this one.
    expect(session().masks.otsuOf(0, 0)).toBeUndefined();
    const otsu = { code: 41, samples: 9, planes: [0], isExact: true, isUsual: true };
    engine().otsu = (() => Promise.resolve(otsu)) as never;
    session().apply(setThreshold(0, 50));
    expect(await session().masks.save(0)).toBe(true);
    const { selections } = saveMasks.mock.calls[0][0];
    expect(Object.keys(selections)).toEqual(["c0:t0:DAPI"]);
    const entry = selections["c0:t0:DAPI"];
    expect(entry).toMatchObject({ threshold_value: 50, expected_revision: 1 });
    expect(entry).toHaveProperty("channel_name", "DAPI");
    expect(entry).not.toHaveProperty("image");
    const { image, value } = entry.threshold_provenance;
    expect([image, value]).toEqual(["A/1/0", 41]);
  });
});

describe("going from well to well", () => {
  /** The server and the engine have answered, but nothing has been drawn yet. */
  const describeField = async (path: string, plate = fieldsOf(path.split("/", 2).join("/"))) => {
    server.last.answer(200, { image: path, store: "v1", ultra: { plate } });
    await settled();
    engine().show(openedLike(STAINS));
    await settled();
  };
  const draw = () => engine().events.onReport(drawn);
  let drawn: Report;
  const addresses = () =>
    server.requests.map(({ url }) => decodeURIComponent(url.split("image=")[1] ?? ""));

  beforeEach(() => {
    drawn = reportOn(session());
  });

  it("changes the controls with the picture, or after a quarter of a second", async () => {
    controller.openPicture("A/2/0");
    expect(controller.status.get()).toEqual({ kind: "opening", isSameFile: true });
    await describeField("A/2/0");
    await vi.advanceTimersByTimeAsync(100);
    expect(controller.status.get().kind).toBe("opening");
    draw();
    expect(controller.status.get()).toMatchObject({ kind: "open", picture: "A/2/0" });
    controller.openPicture("B/3/0");
    await describeField("B/3/0");
    await vi.advanceTimersByTimeAsync(249);
    expect(controller.status.get().kind).toBe("opening");
    await vi.advanceTimersByTimeAsync(1);
    expect(controller.status.get().kind).toBe("open");
  });

  it("shows what somebody passes who goes on quickly, and then the last one", async () => {
    for (const path of ["A/2/0", "B/3/0", "A/1/1", "B/3/1"]) controller.openPicture(path);
    expect(controller.asked.get()).toBe("B/3/1");
    expect(addresses()).toEqual(["", "A/2/0"]);
    await describeField("A/2/0");
    draw();
    expect(addresses()).toEqual(["", "A/2/0", "B/3/1"]);
    expect(controller.status.get()).toEqual({ kind: "opening", isSameFile: true });
  });

  it("shows each field that somebody passes", async () => {
    controller.openPicture("A/1/1");
    controller.openPicture("A/1/0");
    await describeField("A/1/1");
    expect(addresses()).toEqual(["", "A/1/1"]);
    draw();
    expect(addresses()).toEqual(["", "A/1/1", "A/1/0"]);
  });

  it("does not wait for a picture that takes long", async () => {
    controller.openPicture("A/2/0");
    controller.openPicture("B/3/0");
    await vi.advanceTimersByTimeAsync(249);
    expect(addresses()).toEqual(["", "A/2/0"]);
    await vi.advanceTimersByTimeAsync(1);
    expect(addresses()).toEqual(["", "A/2/0", "B/3/0"]);
    expect(server.requests[1].signal.aborted).toBe(true);
  });

  it("keeps the field that somebody looks at, whatever it is called in the next well", async () => {
    const twice = (well: string, ...taken: string[]): Plate => ({
      ...fieldsOf(well),
      acquisitions: [{ id: "1" }, { id: "2" }],
      fields: taken.map((acquisition, name) => ({ path: `${well}/${name}`, acquisition })),
    });
    controller.open(requestFor("twice"));
    await describeField("A/1/0", twice("A/1", "1", "1", "2"));
    // The first one of the second acquisition.
    controller.openPicture("A/1/2");
    await describeField("A/1/2", twice("A/1", "1", "1", "2"));
    draw();
    // One of the first is missing here, and its writer has counted on.
    controller.openPicture("A/2/2");
    server.last.answer(200, { image: "A/2/0", ultra: { plate: twice("A/2", "1", "2") } });
    await settled();
    expect(addresses().slice(-2)).toEqual(["A/2/2", "A/2/1"]);
    await describeField("A/2/1", twice("A/2", "1", "2"));
    draw();
    expect(controller.asked.get()).toBe("A/2/1");
    expect(controller.status.get()).toMatchObject({ picture: "A/2/1" });
  });

  describe("on a slow line", () => {
    /** A well whose fields have these names. */
    const withFields = (well: string, ...names: number[]): Plate => ({
      ...fieldsOf(well),
      fields: names.map((name) => ({ path: `${well}/${name}` })),
    });
    /** Goes on before the server has said anything, and then it answers. */
    const goOn = async (steps: string[], pause: number, last: string, plate: Plate) => {
      for (const path of steps) {
        controller.openPicture(path);
        await vi.advanceTimersByTimeAsync(pause);
      }
      await vi.advanceTimersByTimeAsync(300);
      await describeField(last, plate);
      await vi.advanceTimersByTimeAsync(300);
    };

    it.each([0, 100, 300])("ends at the field that was asked for last, every %i ms", async (ms) => {
      controller.open(requestFor("many"));
      await describeField("A/1/0", withFields("A/1", 0, 1, 2, 3));
      const inOpen = ["A/1/1", "A/1/2", "A/1/3"];
      await goOn(inOpen, ms, "A/1/3", withFields("A/1", 0, 1, 2, 3));
      expect(controller.status.get()).toMatchObject({ kind: "open", picture: "A/1/3" });
      // The next well, and there the field before.
      await goOn(["A/2/3", "A/2/2"], ms, "A/2/2", withFields("A/2", 0, 1, 2, 3));
      expect(controller.status.get()).toMatchObject({ kind: "open", picture: "A/2/2" });
      expect(controller.asked.get()).toBe("A/2/2");
    });

    it("finds this field also where it has another name", async () => {
      controller.open(requestFor("names"));
      await describeField("A/1/1", withFields("A/1", 1, 2));
      controller.openPicture("A/2/1");
      controller.openPicture("A/2/2");
      await vi.advanceTimersByTimeAsync(300);
      // The second one is called 1 here.
      server.last.answer(200, { image: "A/2/2", ultra: { plate: withFields("A/2", 0, 1, 2) } });
      await settled();
      expect(addresses().slice(-2)).toEqual(["A/2/2", "A/2/1"]);
    });
  });

  it("goes back if a field cannot be opened, and goes on with the one from before", async () => {
    controller.openPicture("A/1/1");
    server.last.answer(422, { error: "lens_unreadable", reason: "metadata" });
    await settled();
    await answer("A/1/0");
    expect(session().notices.notice.get()?.text).toMatch(/^A1, field 2 couldn’t be opened/);
    await go("A/2/0");
    expect(addresses()).toEqual(["", "A/1/1", "", "A/2/0"]);
    expect(controller.status.get()).toMatchObject({ kind: "open", picture: "A/2/0" });
  });

  it("opens a well without the field that cannot be opened there", async () => {
    const plate = { ...fieldsOf("B/3"), fields: [{ path: "B/3/0" }] };
    await go("A/1/1");
    // This well has only one, and the wish stays.
    controller.openPicture("B/3/1");
    await describeField("B/3/0", plate);
    draw();
    for (const isRefused of [true, false]) {
      controller.openPicture("A/2/0");
      server.last.answer(200, { image: "A/2/0", store: "v1", ultra: { plate: fieldsOf("A/2") } });
      await settled();
      if (!isRefused) break;
      server.last.answer(422, { error: "lens_unreadable", reason: "metadata" });
      await settled();
      await describeField("B/3/0", plate);
      draw();
    }
    engine().show(openedLike(STAINS));
    await vi.advanceTimersByTimeAsync(300);
    expect(controller.status.get()).toMatchObject({ kind: "open", picture: "A/2/0" });
  });

  it("goes back if a well cannot be opened, says why, and passes it from then on", async () => {
    controller.openPicture("A/2/0");
    server.last.answer(422, { error: "lens_unreadable", reason: "metadata" });
    await settled();
    expect(controller.asked.get()).toBeNull();
    expect(controller.status.get()).toEqual({ kind: "opening", isSameFile: true });
    expect([...controller.lost]).toEqual(["A/2/0"]);
    await answer("A/1/0");
    expect(session().notices.notice.get()?.text).toBe(
      "Well A2 couldn’t be opened. Its metadata is missing or not valid",
    );
  });

  it("goes on if somebody has done so before a well was refused", async () => {
    controller.openPicture("A/2/0");
    controller.openPicture("B/3/0");
    server.last.answer(404, { error: "nothing" });
    await settled();
    expect(addresses()).toEqual(["", "A/2/0", "B/3/0"]);
    await answer("B/3/0");
    const { text } = session().notices.notice.get()!;
    expect(text).toBe("Well A2 couldn’t be opened. It has no picture");
  });

  it("shows all wells as labels if the first one looks so and is called so", async () => {
    const answerAs = async (path: string, semantics?: "labels") => {
      const plate = fieldsOf(path.split("/", 2).join("/"));
      server.last.answer(200, { image: path, ultra: { plate, semantics } });
      await settled();
      engine().show(openedLike({ ...STAINS, semantics, channels: [{}] }));
      await settled();
    };
    const requests = () => server.requests.map(({ url }) => url.replace(/.*[?]/, ""));
    controller.open({ ...requestFor("nuclei"), name: "nuclei_labels.zarr" });
    const contrast = vi.spyOn(engine(), "contrast");
    contrast.mockResolvedValue(contrastLike({ low: 0, high: 9 }, { looksLikeLabels: true }));
    await answerAs("A/1/0");
    await answerAs("A/1/0", "labels");
    expect(session().file.isLabels).toBe(true);
    controller.openPicture("A/2/0");
    await answerAs("A/2/0");
    expect(requests().slice(2)).toEqual([
      "semantics=labels",
      "image=A%2F2%2F0",
      "image=A%2F2%2F0&semantics=labels",
    ]);
    expect(contrast).toHaveBeenCalledTimes(1);
  });

  it("shows all wells in grays if the first one was, whatever they are called", async () => {
    controller.open({ ...requestFor("nuclei"), name: "nuclei_labels.zarr" });
    const cells = { ...STAINS, channels: [{}] };
    await answer("A/1/0", cells);
    controller.openPicture("A/2/0");
    server.last.answer(200, { image: "A/2/0", ultra: { plate: fieldsOf("A/2") } });
    await settled();
    const contrast = vi.spyOn(engine(), "contrast");
    engine().show(openedLike(cells));
    await settled();
    expect(contrast).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(250);
    expect(session().file.isLabels).toBe(false);
  });

  it("takes its numbers for the same in all wells", async () => {
    controller.setMeaning("labels");
    await answer("A/1/0", { ...STAINS, semantics: "labels", channels: [{}] });
    controller.openPicture("A/2/0");
    server.last.answer(200, { image: "A/2/0", ultra: { plate: fieldsOf("A/2") } });
    await settled();
    expect(server.last.url).toContain("semantics=labels");
  });
});
