import { describe, expect, it } from "vitest";
import type { Vec3 } from "../engine/protocol";
import {
  CELLS,
  DEEP_PHOTO,
  fileLike,
  ORGANS,
  PHOTO,
  SCAN,
  STAINS,
  type FileLike,
} from "../testing";
import { firstState } from "./first";
import {
  all,
  awaitsWindow,
  chooseActive,
  chooseDirection,
  chooseView,
  continueFrom,
  dropPoint,
  findWindow,
  isCut,
  isSameKind,
  moveEnd,
  putPoint,
  resetCut,
  setCut,
  setDrawing,
  setEnd,
  setLook,
  setMeasuring,
  setSlice,
  setTime,
  setVolume,
  setWindow,
  stepSlice,
  stepTime,
  tidyChannels,
  toggleChannel,
  type Cover,
  type Edit,
  type LensState,
  type Spot,
} from "./state";

/** Whoever writes into it, throws. */
const frozen = <T>(value: T): T => {
  if (typeof value === "object" && value !== null) {
    Object.values(value).forEach(frozen);
    Object.freeze(value);
  }
  return value;
};

/** What is set after these edits. Nothing that was there before may be written into. */
const after = (like: FileLike, ...edits: Edit[]): LensState => {
  const file = fileLike(like);
  return edits.reduce((state, edit) => frozen(edit(state, file)), frozen(firstState(file)));
};

const WINDOW = { low: 10, high: 20 };
const SPOT: Spot = { place: [100.25, 40.5, 48], across: 2, time: 0 };

describe("nothing changes that nobody touched", () => {
  /** Everything is different from what it is at first. */
  const busy = [
    chooseView("slices"),
    chooseDirection(1),
    chooseView("metadata"),
    setTime(5),
    putPoint([9, 9, 9]),
    toggleChannel(0),
    chooseActive(2),
    setDrawing({ mixing: "maximum", isSmooth: true, thickness: 3, projection: "mean" }),
    setDrawing({ hasCrosshair: false }),
    setCut(0, [5, 6]),
    setMeasuring(true),
    setEnd({ ...SPOT, time: 5 }),
  ];

  it.each<[string, Edit, (keyof LensState)[]]>([
    ["another slice is chosen", setSlice(2, 7), ["point"]],
    ["another time point is chosen", setTime(3), ["time"]],
    ["a channel is switched on", toggleChannel(3), ["shown", "tried", "active"]],
    ["one is switched off", toggleChannel(1), ["shown"]],
    ["the one whose contrast is set is switched off", toggleChannel(2), ["shown", "active"]],
    ["another one has its contrast set", chooseActive(1), ["active"]],
    ["the list of all channels is opened", tidyChannels(), ["tried"]],
    ["another view is chosen", chooseView("volume"), ["view", "cover"]],
    ["the same view is chosen", chooseView("slices"), ["cover"]],
    ["another direction is chosen", chooseDirection(0), ["across"]],
    ["a channel has another contrast", setWindow(1, WINDOW), ["channels"]],
    ["the point is put somewhere", putPoint([1, 2, 3]), ["point"]],
    ["the cross is taken away", dropPoint(), ["isPointSet"]],
    ["the volume is cut", setCut(2, [3, 9]), ["volume"]],
    ["the cut is taken back", resetCut(), ["volume"]],
    ["slices are drawn in another way", setDrawing({ mixing: "add" }), ["mixing"]],
    ["the end of a line is moved", moveEnd({ ...SPOT, place: [1, 1, 48], time: 5 }), ["line"]],
    ["it is set", setEnd({ ...SPOT, time: 5 }), ["line"]],
    ["measuring is over", setMeasuring(false), ["isMeasuring", "line"]],
  ])("when %s", (_, edit, changed) => {
    const [before, state] = [after(CELLS, ...busy), after(CELLS, ...busy, edit)];
    const textOf = (part: unknown) => JSON.stringify(part);
    const different = (Object.keys(before) as (keyof LensState)[]).filter(
      (key) => textOf(state[key]) !== textOf(before[key]),
    );
    expect(different.sort()).toEqual([...changed].sort());
  });

  it("in the other channels when one is set, nor in the rest of its look", () => {
    const { channels } = after(CELLS);
    const look = { ...channels[1], gamma: 2 };
    expect(after(CELLS, setLook(1, { gamma: 2 })).channels).toEqual([
      channels[0],
      look,
      channels[2],
      channels[3],
    ]);
  });

  it("in the rest of a volume when a part of it is set", () => {
    const { volume } = after(CELLS);
    expect(after(CELLS, setVolume({ density: 0.4 })).volume).toEqual({ ...volume, density: 0.4 });
  });
});

describe("the views", () => {
  it("are 2D and what the file says about itself for data without depth", () => {
    const flat = { ...CELLS, size: [512, 300, 1] as Vec3 };
    expect(after(flat, chooseView("slices")).view).toBe("2d");
    expect(after(flat, chooseView("volume")).view).toBe("2d");
    expect(after(flat, chooseDirection(0)).across).toBe(2);
    expect(after(flat, chooseView("metadata")).cover).toBe("metadata");
  });

  it("have the data among them only if there is more in the file than pictures", () => {
    expect(after(CELLS, chooseView("data")).cover).toBeNull();
    expect(after({ ...CELLS, hasMore: true }, chooseView("data")).cover).toBe("data");
  });

  it("come back from behind what covers them as they were", () => {
    for (const cover of ["data", "metadata"] as const) {
      const state = after({ ...CELLS, hasMore: true }, chooseView("slices"), chooseView(cover));
      expect(state).toMatchObject({ view: "slices", cover });
      for (const like of [CELLS, PHOTO]) {
        const shown = after({ ...like, hasMore: true }, chooseView(cover), chooseView("2d"));
        expect(shown.cover).toBeNull();
      }
    }
  });
});

describe("slices and time points end where the data ends", () => {
  it("whichever way one goes there", () => {
    expect(after(CELLS, stepSlice(2, 1)).point).toEqual([512, 512, 49]);
    expect(after(CELLS, stepSlice(2, 900)).point).toEqual([512, 512, 95]);
    expect(after(CELLS, setSlice(0, -4)).point).toEqual([0, 512, 48]);
    expect(after(CELLS, stepTime(1)).time).toBe(1);
    expect(after(CELLS, setTime(12)).time).toBe(11);
    expect(after(CELLS, stepTime(-1)).time).toBe(0);
  });

  it("and beyond the end nothing happens at all", () => {
    const file = fileLike(CELLS);
    const last = after(CELLS, setSlice(2, 95), setTime(11));
    expect(stepSlice(2, 1)(last, file)).toBe(last);
    expect(stepTime(1)(last, file)).toBe(last);
  });

  it("and a number between two of them is the nearest one", () => {
    expect(after(CELLS, setSlice(2, 6.4)).point[2]).toBe(6);
    expect(after(CELLS, setTime(6.6)).time).toBe(7);
  });
});

describe("the point", () => {
  it("is always a whole sample, also at the edge of the data", () => {
    expect(after(CELLS, putPoint([10.4, 10.5, 47.9])).point).toEqual([10, 11, 48]);
    expect(after(CELLS, putPoint([-0.5, 1023.49, 95.4])).point).toEqual([0, 1023, 95]);
  });

  it("has a cross once somebody has put it. Taking the cross away keeps the slices", () => {
    const put = putPoint([1, 2, 3]);
    expect(after(CELLS, put).isPointSet).toBe(true);
    expect(after(CELLS, put, dropPoint())).toMatchObject({ isPointSet: false, point: [1, 2, 3] });
  });
});

describe("channels", () => {
  const many = (count: number) => Array.from({ length: count }, (_, n) => toggleChannel(10 + n));

  it("are at most 8 at a time", () => {
    const eight = after(STAINS, ...many(5));
    expect(eight.shown).toEqual([0, 1, 2, 10, 11, 12, 13, 14]);
    expect(toggleChannel(43)(eight, fileLike(STAINS))).toBe(eight);
    expect(after(STAINS, ...many(5), toggleChannel(0), toggleChannel(43)).shown).toHaveLength(8);
  });

  it("are at least one", () => {
    const state = after(CELLS, toggleChannel(0), toggleChannel(1), toggleChannel(2));
    expect(state.shown).toEqual([2]);
  });

  it("stay in the order of the file", () => {
    expect(after(STAINS, toggleChannel(30), toggleChannel(4)).shown).toEqual([0, 1, 2, 4, 30]);
  });

  it("have their contrast set when they are switched on for the first time, and only then", () => {
    expect(after(CELLS, toggleChannel(3)).active).toBe(3);
    const again = [toggleChannel(3), chooseActive(1), toggleChannel(3), toggleChannel(3)];
    expect(after(CELLS, ...again)).toMatchObject({ shown: [0, 1, 2, 3], active: 1 });
  });

  it("leave the contrast to the first in the picture when the one is switched off", () => {
    expect(after(CELLS, chooseActive(1), toggleChannel(1)).active).toBe(0);
    expect(after(CELLS, chooseActive(1), toggleChannel(0)).active).toBe(1);
  });

  it("have no contrast to set while they are not in the picture", () => {
    expect(after(CELLS, chooseActive(3)).active).toBe(0);
  });

  it("keep their line when they are switched off, until the list of all is opened", () => {
    const off = [toggleChannel(30), toggleChannel(1), toggleChannel(30)];
    expect(after(STAINS, ...off)).toMatchObject({ shown: [0, 2], tried: [0, 1, 2, 30] });
    expect(after(STAINS, ...off, tidyChannels()).tried).toEqual([0, 2]);
  });

  it("keep everything that was set for them while they are not in the picture", () => {
    const look = { window: WINDOW, gamma: 1.5, invert: true, color: { solid: "#123456" } };
    const state = after(CELLS, setLook(1, look), toggleChannel(1), toggleChannel(1));
    expect(state.channels[1]).toMatchObject(look);
  });

  it("are one at a time for labels, each with a line of its own", () => {
    const labels = { ...ORGANS, channels: Array.from({ length: 9 }, () => ({})) };
    const state = after(labels, toggleChannel(5));
    expect(state).toMatchObject({ shown: [5], tried: [0, 5], active: 5 });
    expect(toggleChannel(5)(state, fileLike(labels))).toBe(state);
  });

  it("are one picture in a colour picture", () => {
    expect(after(PHOTO, toggleChannel(1)).shown).toEqual([0, 1, 2]);
  });

  it("that the file does not have cannot be switched on", () => {
    expect(after(CELLS, toggleChannel(4)).shown).toEqual([0, 1, 2]);
  });
});

describe("a window that was found", () => {
  const found = { low: 0, high: 900 };

  it("is shown for now, and changes once, when a better one is there. After that it stays", () => {
    const provisional = after(SCAN, findWindow(0, WINDOW, true));
    expect(provisional.channels[0]).toMatchObject({ window: WINDOW, isProvisional: true });
    expect(awaitsWindow(provisional, 0)).toBe(true);
    const state = after(SCAN, findWindow(0, WINDOW, true), findWindow(0, found));
    expect(state.channels[0]).toMatchObject({ window: found, isProvisional: false });
    expect(findWindow(0, WINDOW)(state, fileLike(SCAN))).toBe(state);
  });

  it("gives way to what somebody has set in the meantime", () => {
    const set = [setWindow(0, WINDOW), findWindow(0, found)];
    const kept = { window: WINDOW, isProvisional: false };
    expect(after(SCAN, ...set).channels[0]).toMatchObject(kept);
    expect(after(SCAN, findWindow(0, found, true), ...set).channels[0]).toMatchObject(kept);
  });

  it("is that of all three colours of a picture, as is one that somebody sets", () => {
    const windows = (...edits: Edit[]) =>
      after(DEEP_PHOTO, ...edits).channels.map(({ window }) => window);
    expect(windows(findWindow(0, found))).toEqual([found, found, found]);
    expect(windows(findWindow(0, found), setWindow(0, WINDOW))).toEqual([WINDOW, WINDOW, WINDOW]);
  });

  it("does not take the place of the one in the file", () => {
    expect(after(CELLS, findWindow(0, found)).channels[0].window).toEqual({ low: 100, high: 2000 });
    expect(awaitsWindow(after(CELLS), 99)).toBe(false);
  });
});

describe("a cut", () => {
  const cutOf = (...edits: Edit[]) => after(CELLS, ...edits).volume.cut;

  it("leaves the samples from one to another, whichever is the first", () => {
    expect(cutOf(setCut(2, [9, 3]))).toEqual([
      [0, 1023],
      [0, 1023],
      [3, 9],
    ]);
    expect(cutOf(setCut(0, [2.6, 9.4]))[0]).toEqual([3, 9]);
  });

  it("always leaves at least one sample of the data", () => {
    expect(cutOf(setCut(2, [5, 5]))[2]).toEqual([5, 5]);
    expect(cutOf(setCut(2, [900, 950]))[2]).toEqual([95, 95]);
    expect(cutOf(setCut(2, [-9, -2]))[2]).toEqual([0, 0]);
  });

  it("is one only while something is missing, and can be taken back", () => {
    const file = fileLike(CELLS);
    expect(isCut(after(CELLS, setCut(1, [1, 1023])), file)).toBe(true);
    expect(isCut(after(CELLS, setCut(1, [0, 1022])), file)).toBe(true);
    expect(isCut(after(CELLS, setCut(1, [0, 1023])), file)).toBe(false);
    expect(cutOf(setCut(0, [3, 9]), setCut(2, [3, 9]), resetCut())).toEqual(cutOf());
  });
});

describe("a measured line", () => {
  const END: Spot = { ...SPOT, place: [160.25, 120.5, 48] };
  const lineOf = (...edits: Edit[]) => after(CELLS, setMeasuring(true), ...edits).line;

  it("has two ends, which may lie between samples", () => {
    expect(lineOf(setEnd(SPOT))).toMatchObject({ from: SPOT.place, to: SPOT.place, isDone: false });
    expect(lineOf(setEnd(SPOT), setEnd(END))).toEqual({
      from: SPOT.place,
      to: END.place,
      isDone: true,
      across: 2,
      slice: 48,
      time: 0,
    });
  });

  it("follows the pointer until its second end is set, and not after that", () => {
    expect(lineOf(moveEnd(END))).toBeNull();
    expect(lineOf(setEnd(SPOT), moveEnd(END))).toMatchObject({ to: END.place, isDone: false });
    const done = [setEnd(SPOT), setEnd(END), moveEnd(SPOT)];
    expect(lineOf(...done)).toMatchObject({ to: END.place, isDone: true });
  });

  it("makes way for a new one", () => {
    const next = lineOf(setEnd(SPOT), setEnd(END), setEnd(END));
    expect(next).toMatchObject({ from: END.place, to: END.place, isDone: false });
  });

  it.each<[string, Spot]>([
    ["slice", { ...END, place: [160.25, 120.5, 49] }],
    ["direction", { ...END, place: [160.25, 48, 48], across: 1 }],
    ["time", { ...END, time: 1 }],
  ])("belongs to its %s: elsewhere it does not follow, and a click begins another", (_, spot) => {
    expect(lineOf(setEnd(SPOT), moveEnd(spot))).toMatchObject({ to: SPOT.place });
    expect(lineOf(setEnd(SPOT), setEnd(spot))).toMatchObject({ from: spot.place, isDone: false });
  });

  it("goes when measuring is switched off", () => {
    expect(lineOf(setEnd(SPOT), setEnd(END), setMeasuring(false))).toBeNull();
    expect(lineOf(setEnd(SPOT), setEnd(END), setMeasuring(true))).not.toBeNull();
  });
});

describe("files with their samples at the same places", () => {
  const seen = [
    chooseView("volume"),
    chooseDirection(1),
    setTime(3),
    putPoint([10, 20, 30]),
    setCut(2, [3, 9]),
    setWindow(0, WINDOW),
    toggleChannel(3),
    setDrawing({ thickness: 5 }),
  ];
  /** The second file, when it is opened after `seen` was done in the first. */
  const next = (before: FileLike, like: FileLike, own: Edit[] = []) => {
    const state = after(like, ...own);
    const file = fileLike(like);
    return continueFrom({ state: after(before, ...seen), file: fileLike(before) })(state, file);
  };
  const OTHER: FileLike = { ...CELLS, channels: [{ name: "Nuclei" }] };

  it("share what is looked at and from where, and nothing else", () => {
    const own = after(OTHER);
    const state = next(CELLS, OTHER);
    expect(state).toEqual({
      ...own,
      view: "volume",
      across: 1,
      time: 3,
      point: [10, 20, 30],
      isPointSet: true,
      volume: { ...own.volume, cut: [own.volume.cut[0], own.volume.cut[1], [3, 9]] },
    });
  });

  it("keep their own time if the one before has none", () => {
    const labels: FileLike = { ...CELLS, times: 1, semantics: "labels", channels: [{}] };
    expect(next(labels, CELLS, [setTime(7)])).toMatchObject({ time: 7, point: [10, 20, 30] });
    expect(next(CELLS, labels)).toMatchObject({ time: 0, point: [10, 20, 30] });
    // The fourth of twelve time points, and the second of two.
    expect(next(CELLS, { ...CELLS, times: 2 }).time).toBe(1);
    expect(next({ ...CELLS, times: 2 }, CELLS, [setTime(7)]).time).toBe(1);
  });

  it("go on showing what they say about themselves, and their data if they have any", () => {
    const coverOf = (cover: Cover, next: FileLike) => {
      const like = { ...CELLS, hasMore: true };
      const before = { state: after(like, chooseView(cover)), file: fileLike(like) };
      return continueFrom(before)(after(next), fileLike(next)).cover;
    };
    expect(coverOf("metadata", OTHER)).toBe("metadata");
    expect(coverOf("data", { ...OTHER, hasMore: true })).toBe("data");
    expect(coverOf("data", OTHER)).toBeNull();
  });

  it("share nothing if their samples are elsewhere", () => {
    const own = after(SCAN);
    const other = { state: after(CELLS, ...seen), file: fileLike(CELLS) };
    expect(continueFrom(other)(own, fileLike(SCAN))).toBe(own);
  });

  it("can take over all settings only if they are of the same kind", () => {
    const isSame = (change: Partial<FileLike>) =>
      isSameKind(fileLike(CELLS), fileLike({ ...CELLS, ...change }));
    expect(isSame({})).toBe(true);
    expect(isSame({ size: [1024, 1024, 95] })).toBe(false);
    expect(isSame({ semantics: "labels" })).toBe(false);
    expect(isSame({ semantics: "rgb" })).toBe(false);
    expect(isSame({ times: 11 })).toBe(false);
    expect(isSame({ channels: [{}, {}, {}] })).toBe(false);
  });
});

it("applies several edits one after the other", () => {
  const edits = all(setSlice(2, 10), stepSlice(2, 5), chooseView("slices"));
  expect(after(CELLS, edits)).toMatchObject({ point: [512, 512, 15], view: "slices" });
});
