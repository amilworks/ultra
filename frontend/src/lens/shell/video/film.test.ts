import { beforeEach, describe, expect, it, vi } from "vitest";
import type { CapturedPixels } from "../../engine/protocol";
import { findWindow, setWindow } from "../../model/state";
import { plansFor, type Plan } from "../../model/video";
import type { LensSession } from "../../session/session";
import { CELLS, reportOn, SCAN, sessionFor, type FileLike } from "../../testing";
import { Encoder } from "./encoder";
import { film } from "./film";

/** What is drawn is opaque. Nothing is on a canvas that the browser has emptied. */
let alpha: number;
const penOf = (canvas: HTMLCanvasElement) => ({
  canvas,
  drawImage: () => {},
  getImageData: (_x: number, _y: number, width: number, height: number) => {
    return { width, height, data: [0, 0, 0, alpha] };
  },
});
const canvases: HTMLCanvasElement[] = [];
vi.mock("../picture", () => ({
  drawStage: (canvas: HTMLCanvasElement, _stage: Element, { width, height }: CapturedPixels) => {
    canvases.push(canvas);
    return penOf(Object.assign(canvas, { width, height }));
  },
}));

/** A stand-in for the encoder that remembers the pictures of each video. */
const videos: { size: string; pictures: number }[] = [];
/** After so many pictures it stops. */
let limit: number;
beforeEach(() => {
  alpha = 255;
  canvases.length = 0;
  videos.length = 0;
  limit = Infinity;
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (
    this: HTMLCanvasElement,
  ) {
    return penOf(this) as never;
  });
  vi.spyOn(Encoder, "open").mockImplementation(({ width, height }) => {
    const video = { size: `${width} × ${height}`, pictures: 0 };
    videos.push(video);
    return Promise.resolve({
      add: () => {
        if (video.pictures === limit) return Promise.reject(new Error("no encoder any more"));
        video.pictures += 1;
        return Promise.resolve();
      },
      finish: () => Promise.resolve(new Blob(["video"])),
      close: () => {},
    } as unknown as Encoder);
  });
});

/** A session whose pictures are at rest at once, and what was on the stage in each of them. */
const open = (like: FileLike, change: Parameters<typeof sessionFor>[1] = {}) => {
  const { session, engine } = sessionFor(like, change);
  session.onReport(reportOn(session));
  const taken: string[] = [];
  let answer: (count: number) => Partial<CapturedPixels> | DOMException = () => ({});
  vi.spyOn(session, "capture").mockImplementation(() => {
    const { time, point } = session.state.get();
    taken.push(`${point.join()} at ${time}`);
    const next = answer(taken.length);
    if (next instanceof DOMException) return Promise.reject(next);
    const whole = { width: 800, height: 600, pixels: new Uint8Array(), isUnfinished: false };
    return Promise.resolve({ ...whole, ...next });
  });
  const plan = (label: string, part: Partial<Plan> = {}): Plan => ({
    ...plansFor(session.file, session.state.get()).find((one) => one.label === label)!,
    ...part,
  });
  const make = (
    wanted: Plan,
    signal = new AbortController().signal,
    onPicture: (count: number) => void = () => {},
  ) => film(session, document.createElement("div"), wanted, signal, onPicture);
  const when = (next: typeof answer) => (answer = next);
  return { session, engine, taken, plan, make, when };
};
const stateOf = (session: LensSession) => {
  const { state, cameras } = session.keep();
  return { ...state, cameras };
};

describe("a video", () => {
  it("has every step from the first to the last, once and in order", async () => {
    const { session, taken, plan, make } = open(CELLS, { time: 7 });
    const before = stateOf(session);
    const counts: number[] = [];
    await make(plan("Time", { first: 2, last: 5 }), undefined, (count) => counts.push(count));
    expect(taken).toEqual([2, 3, 4, 5].map((time) => `512,512,48 at ${time}`));
    expect(counts).toEqual([1, 2, 3, 4]);
    expect(videos).toEqual([{ size: "800 × 600", pictures: 4 }]);
    expect(stateOf(session)).toEqual(before);
  });

  it.each([
    { of: "slices", view: "2d", label: "Time", said: ["time 0", "time 1", "time 2", "null 7"] },
    // While time plays, the engine may show a volume coarser than at rest.
    { of: "a volume", view: "volume", label: "Time", said: ["null 0", "null 1", "null 2", "null 7"] },
    { of: "both", view: "slices", label: "Time", said: ["null 0", "null 1", "null 2", "null 7"] },
    { of: "a volume that stands still", view: "slices", label: "Z", said: ["z 7", "null 7"] },
  ] as const)("tells the engine what it goes through: $label of $of", async (one) => {
    const { session, engine, plan, make } = open(CELLS, { time: 7, view: one.view });
    vi.mocked(session.capture).mockRestore();
    engine.told.length = 0;
    await make(plan(one.label, { first: 0, last: 2 }));
    const views = () => engine.told.flatMap((told) => ("view" in told ? [told.view] : []));
    const said = () => views().map(({ playing, time }) => `${playing} ${time}`);
    await vi.waitFor(() => expect([...new Set(said())]).toEqual(one.said));
  });

  it("has a canvas of its own for each picture, because a browser may empty one", async () => {
    const { plan, make } = open(CELLS);
    await make(plan("Time", { last: 3 }));
    expect(new Set(canvases).size).toBe(4);
    // None of them holds memory any more.
    expect(canvases.map(({ width }) => width)).toEqual([0, 0, 0, 0]);
    alpha = 0;
    await expect(make(plan("Time"))).rejects.toThrow("the canvas is empty");
  });

  it("is known to the session as long as it is made, also if that fails", async () => {
    const { session, plan, make, when } = open(CELLS);
    const known: boolean[] = [];
    when(() => {
      known.push(session.isFilmed.get());
      return {};
    });
    await make(plan("Time", { last: 1 }));
    known.push(session.isFilmed.get());
    limit = 0;
    await expect(make(plan("Time"))).rejects.toThrow("no encoder any more");
    known.push(session.isFilmed.get());
    expect(known).toEqual([true, true, false, true, false]);
  });

  it("asks again for a picture that is not finished, and leaves none out", async () => {
    const { taken, plan, make, when } = open(CELLS);
    when((count) => ({ isUnfinished: count === 2 || count === 3 }));
    await make(plan("Time", { last: 2 }));
    expect(taken.map((one) => one.slice(-1))).toEqual(["0", "1", "1", "1", "2"]);
    expect(videos[0].pictures).toBe(3);
  });

  it("shows one turn of the volume, and the camera is back afterwards", async () => {
    const { session, plan, make } = open(SCAN, { view: "volume" });
    const before = stateOf(session);
    const place = vi.spyOn(session, "gesture");
    await make(plan("Turn"));
    const turns = place.mock.calls.map(([, gesture]) => JSON.stringify(gesture));
    // One for each picture, and the way back to the first.
    expect(turns).toHaveLength(241);
    expect(new Set(turns).size).toBe(240);
    expect(turns[240]).toBe(turns[0]);
    expect(videos[0].pictures).toBe(240);
    expect(stateOf(session)).toEqual(before);
  });

  it("has an even number of pixels, and not more than encoders take", async () => {
    const sizeOf = async (width: number, height: number) => {
      const { plan, make, when } = open(CELLS);
      when(() => ({ width, height }));
      await make(plan("Time", { last: 0 }));
      return videos[videos.length - 1].size;
    };
    expect(await sizeOf(577, 295)).toBe("576 × 294");
    expect(await sizeOf(3784, 2672)).toBe("3262 × 2304");
    expect(await sizeOf(2553, 4338)).toBe("2304 × 3914");
  });
});

describe("what comes between", () => {
  it("a window of another size: it begins again", async () => {
    const { taken, plan, make, when } = open(CELLS);
    when((count) => (count > 2 ? { width: 400, height: 300 } : {}));
    await make(plan("Time", { last: 3 }));
    expect(videos.map(({ size, pictures }) => `${size}: ${pictures}`)).toEqual([
      "800 × 600: 2",
      "400 × 300: 4",
    ]);
    expect(taken.slice(3).map((one) => one.slice(-1))).toEqual(["0", "1", "2", "3"]);
  });

  it("a contrast that is found only then: it begins again at once", async () => {
    const { session, plan, make, when } = open({ ...CELLS, channels: [{ name: "GFP" }] });
    when((count) => {
      if (count === 2) session.apply(findWindow(0, { low: 5, high: 90 }));
      return {};
    });
    await make(plan("Time", { last: 3 }));
    expect(videos.map(({ pictures }) => pictures)).toEqual([1, 4]);
  });

  it("a contrast that grows with what comes into sight: all of it is seen before", async () => {
    const { session, taken, plan, make, when } = open(CELLS);
    when((count) => {
      if (count === 2 || count === 3) session.apply(setWindow(0, { low: 0, high: 100 * count }));
      return {};
    });
    await make(plan("Time", { last: 3 }));
    expect(taken.map((one) => one.slice(-1)).join("")).toBe("01230123");
    expect(videos).toHaveLength(2);
  });

  it("an encoder that stops: it fails, and all is as before", async () => {
    const { session, plan, make } = open(CELLS, { time: 7 });
    limit = 2;
    await expect(make(plan("Time"))).rejects.toThrow("no encoder any more");
    expect(videos).toEqual([{ size: "800 × 600", pictures: 2 }]);
    expect(session.state.get().time).toBe(7);
  });

  it("an engine that starts again: it waits for its first report, and goes on", async () => {
    const { session, taken, plan, make, when } = open(CELLS);
    when((count) => (count === 2 ? new DOMException("Not needed any more", "AbortError") : {}));
    const video = make(plan("Time", { last: 2 }));
    await vi.waitFor(() => expect(taken).toHaveLength(2));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(taken).toHaveLength(2);
    session.onReport(reportOn(session));
    await video;
    expect(taken.map((one) => one.slice(-1))).toEqual(["0", "1", "1", "2"]);
    expect(videos).toEqual([{ size: "800 × 600", pictures: 3 }]);
  });

  it("somebody who does not want it any more: it stops, and all is as before", async () => {
    const { session, plan, make } = open(CELLS, { time: 7 });
    const end = new AbortController();
    const video = make(plan("Time"), end.signal, () => end.abort());
    await expect(video).rejects.toMatchObject({ name: "AbortError" });
    expect(session.state.get().time).toBe(7);
  });

  it("the same while the encoder stands still: it does not wait for it", async () => {
    const { session, plan, make } = open(CELLS, { time: 7 });
    const [add, close] = [vi.fn(() => new Promise(() => {})), vi.fn()];
    vi.mocked(Encoder.open).mockResolvedValueOnce({ add, close } as unknown as Encoder);
    const end = new AbortController();
    const video = make(plan("Time"), end.signal);
    await vi.waitFor(() => expect(add).toHaveBeenCalled());
    end.abort();
    await expect(video).rejects.toMatchObject({ name: "AbortError" });
    expect(close).toHaveBeenCalledOnce();
    expect(session.state.get().time).toBe(7);
  });

  it("a file that cannot be loaded any more: it fails", async () => {
    const { session, plan, make, when } = open(CELLS);
    when((count) => {
      if (count === 2) session.onReport(reportOn(session, { problem: "changed" }));
      return { isUnfinished: count >= 2 };
    });
    await expect(make(plan("Time"))).rejects.toThrow("nothing more can be loaded");
  });

  it("a file that is closed: it does not touch the next one", async () => {
    const { session, engine, plan, make, when } = open(CELLS, { time: 7 });
    when((count) => {
      if (count < 2) return {};
      session.close();
      engine.told.length = 0;
      return new DOMException("Not needed any more", "AbortError");
    });
    await expect(make(plan("Time"))).rejects.toMatchObject({ name: "AbortError" });
    expect(engine.told).toEqual([]);
  });
});
