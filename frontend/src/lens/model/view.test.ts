import { describe, expect, it } from "vitest";
import {
  CELLS,
  COLOR_STACK,
  DEEP_PHOTO,
  fileLike,
  ORGANS,
  PHOTO,
  SCAN,
  STAINS,
  type FileLike,
} from "../testing";
import type { Course } from "./course";
import { firstState } from "./first";
import {
  all,
  chooseActive,
  chooseView,
  setCut,
  setDrawing,
  setLook,
  setVolume,
  setWindow,
  toggleChannel,
  type Edit,
} from "./state";
import { slicesIn, toView } from "./view";

const viewOf = (like: FileLike, ...edits: Edit[]) => {
  const file = fileLike(like);
  return toView(file, all(...edits)(firstState(file), file), "neurological");
};

describe("a thickness", () => {
  const scan = fileLike(SCAN);

  it("is the same length in all directions, and there is always a slice", () => {
    // Slices are 0.5, 0.5 and 5 mm apart, and there are 512, 512 and 40 of them.
    expect(slicesIn(scan, 0)).toEqual([1, 1, 1]);
    expect(slicesIn(scan, 2)).toEqual([4, 4, 1]);
    expect(slicesIn(scan, 20)).toEqual([40, 40, 4]);
    expect(slicesIn(scan, 1000)).toEqual([512, 512, 40]);
  });

  it("between two whole numbers of slices is the nearest one, and a half goes up", () => {
    expect([12, 12.5, 13].map((thickness) => slicesIn(scan, thickness)[2])).toEqual([2, 3, 3]);
    const fine = fileLike({ size: [50, 50, 50], spacing: [0.1, 0.1, 0.2], unit: "µm" });
    // 0.3, 0.5 and 0.7 µm are 1.5, 2.5 and 3.5 slices.
    expect([0.3, 0.5, 0.7].map((thickness) => slicesIn(fine, thickness)[2])).toEqual([2, 3, 4]);
  });

  it("counts slices where the file has no spacing", () => {
    expect(slicesIn(fileLike({ size: [64, 64, 64] }), 10)).toEqual([10, 10, 10]);
  });

  it("reaches the engine with its projection", () => {
    const view = viewOf(SCAN, setDrawing({ thickness: 20, projection: "minimum" }));
    expect(view.slab).toEqual({ slices: [40, 40, 4], projection: "minimum" });
  });
});

describe("a cut reaches the engine", () => {
  /** How the engine reads the two ends. `engine/docs/picture.md`, A volume, 1. */
  const asRead = ([from, to]: readonly number[], samples: number) => {
    const first = Math.min(Math.floor(from * samples + 0.5), samples - 1);
    return [first, Math.max(Math.floor(to * samples + 0.5) - 1, first)];
  };

  it.each([2, 3, 7, 10, 49, 96])("as the same samples of %i, wherever it is", (samples) => {
    const like: FileLike = { size: [9, 9, samples] };
    for (let first = 0; first < samples; first += 1) {
      for (let last = first; last < samples; last += 1) {
        const clip = viewOf(like, setCut(2, [first, last])).volume?.clip;
        expect(asRead(clip?.[2] ?? [], samples)).toEqual([first, last]);
      }
    }
  });

  it("as everything while nothing is cut", () => {
    expect(viewOf(CELLS).volume?.clip).toEqual([
      [0, 1],
      [0, 1],
      [0, 1],
    ]);
  });
});

describe("the engine is asked for the channels in the picture", () => {
  it("with everything that was set for them, in the order of the file", () => {
    const look = { gamma: 2, invert: true, color: { solid: "#ff8c1a" } };
    const edits = [setWindow(3, { low: 5, high: 6 }), setLook(3, look), toggleChannel(1)];
    const { channels } = viewOf(CELLS, ...edits, toggleChannel(3));
    expect(channels?.map(({ channel }) => channel)).toEqual([0, 2, 3]);
    expect(channels?.[2]).toEqual({ channel: 3, window: { low: 5, high: 6 }, ...look });
  });

  it("also as long as their window is not known", () => {
    const [first] = viewOf(STAINS).channels ?? [];
    expect(first).toMatchObject({ channel: 0, window: null });
  });

  it("as the engine itself has chosen them for a colour picture", () => {
    const { channels } = viewOf(PHOTO, setLook(0, { gamma: 3 }));
    expect(channels).toEqual(fileLike(PHOTO).opened.view.channels);
  });

  it("with one window for the three colours of a picture", () => {
    const window = { low: 0, high: 4095 };
    const { channels } = viewOf(DEEP_PHOTO, setWindow(0, window));
    expect(channels?.map((color) => color.window)).toEqual([window, window, window]);
  });
});

describe("values outside of the window are marked", () => {
  const marksIn = (view: ReturnType<typeof viewOf>) => view.channels.map(({ marks }) => marks);

  it("if somebody wants it, in the channel whose contrast is set", () => {
    const [isOn] = [setDrawing({ hasMarks: true })];
    expect(marksIn(viewOf(CELLS))).toEqual([undefined, undefined, undefined]);
    expect(marksIn(viewOf(CELLS, isOn))).toEqual([true, undefined, undefined]);
    expect(marksIn(viewOf(CELLS, isOn, chooseActive(1)))).toEqual([undefined, true, undefined]);
  });

  it("in all three colours of a picture, because they have one window", () => {
    const marks = marksIn(viewOf(COLOR_STACK, setDrawing({ hasMarks: true })));
    expect(marks).toEqual([true, true, true]);
  });

  it("but not where the window has no width: there nearly everything is outside", () => {
    const threshold = setWindow(0, { low: 50, high: 50 });
    const marks = marksIn(viewOf(CELLS, setDrawing({ hasMarks: true }), threshold));
    expect(marks).toEqual([undefined, undefined, undefined]);
  });
});

describe("the engine draws", () => {
  it("slices smoothly only if somebody wants it, and a volume always", () => {
    const smooth = viewOf(CELLS, setDrawing({ isSmooth: true }));
    expect([viewOf(CELLS), smooth].map(({ interpolation }) => interpolation)).toEqual([
      "nearest",
      "linear",
    ]);
    expect(viewOf(CELLS).volume?.interpolation).toBe("linear");
  });

  it("channels that overlap as their sum, or as the brightest of them", () => {
    const brightest = viewOf(CELLS, setDrawing({ mixing: "maximum" }));
    expect([viewOf(CELLS), brightest].map(({ mixing }) => mixing)).toEqual(["add", "maximum"]);
  });

  it("the crosshair in Slices only", () => {
    expect(viewOf(CELLS).crosshair).toBe(false);
    expect(viewOf(CELLS, chooseView("slices")).crosshair).toBe(true);
    const without = [chooseView("slices"), setDrawing({ hasCrosshair: false })];
    expect(viewOf(CELLS, ...without).crosshair).toBe(false);
  });

  it("as much detail as the screen can show, or all of it", () => {
    const detailOf = (...edits: Edit[]) => {
      const { sliceDetail, volume } = viewOf(CELLS, ...edits);
      return [sliceDetail, volume?.detail];
    };
    const all = setVolume({ isFullDetail: true });
    expect(detailOf(chooseView("volume"))).toEqual(["screen", "screen"]);
    expect(detailOf(chooseView("volume"), all)).toEqual(["full", "full"]);
    // The small volume in Slices does not take it over.
    expect(detailOf(chooseView("slices"), all)).toEqual(["full", "screen"]);
  });

  it("a volume as it was set", () => {
    const look = { mode: "surface", density: 0.3, light: 0.2, surface: { part: 0.4 } } as const;
    expect(viewOf(SCAN, setVolume(look)).volume).toMatchObject({
      mode: "surface",
      density: 0.3,
      lighting: 0.2,
      surface: 0.4,
      cutFaces: true,
    });
  });

  it("the side of the patient that the reader wants", () => {
    const file = fileLike(SCAN);
    expect(toView(file, firstState(file), "radiological").convention).toBe("radiological");
  });
});

it("tells a threshold as the brightness that its value has now", () => {
  const floor = { channel: 0, value: 300 };
  const edits = [setWindow(0, { low: 200, high: 600 }), setVolume({ floor })];
  // 300 is a quarter of the way from 200 to 600, and a tenth of the way from 200 to 1200.
  expect(viewOf(SCAN, ...edits).volume?.floor).toBeCloseTo(0.25, 12);
  const wider = [...edits, setWindow(0, { low: 200, high: 1200 })];
  expect(viewOf(SCAN, ...wider).volume?.floor).toBeCloseTo(0.1, 12);
});

it("never tells a surface to begin where everything darker than the window is, too", () => {
  const drawn = (value: number) => {
    const at = { channel: 0, value };
    const edits = [setWindow(0, { low: 200, high: 600 }), setVolume({ floor: at, surface: at })];
    return viewOf(SCAN, ...edits).volume;
  };
  for (const value of [-1000, 200]) {
    // The engine takes 0.0019 less than it is told as reached. `engine/docs/picture.md`, Surface.
    expect(drawn(value)?.surface).toBeGreaterThan(0.0019);
    expect(drawn(value)?.surface).toBeLessThan(0.005);
    // To hide nothing of what is solid is what somebody may want.
    expect(drawn(value)?.floor).toBe(0);
  }
  expect(drawn(400)).toMatchObject({ surface: 0.5, floor: 0.5 });
  // What is as bright as the end of the window is seen wherever the threshold is.
  expect(drawn(900)).toMatchObject({ surface: 1, floor: 0.999 });
});

it("tells the time and the slices", () => {
  expect(viewOf(ORGANS)).toMatchObject({ time: 0, focus: [256, 256, 20] });
});

it("tells what is gone through, and draws nothing else because of it", () => {
  const file = fileLike(CELLS);
  const along = (course: Course) =>
    toView(file, firstState(file), "neurological", { course, stepMs: 100 });
  const courses = [0, 1, 2, "time"] as const;
  expect(courses.map((course) => along(course).playing)).toEqual(["x", "y", "z", "time"]);
  expect(viewOf(CELLS)).toMatchObject({ playing: null, stepMs: null });
  expect({ ...along("time"), playing: null, stepMs: null }).toEqual(viewOf(CELLS));
});
