import { describe, expect, it } from "vitest";
import type { ChannelReport, DisplayWindow } from "../engine/protocol";
import {
  CELLS,
  COLOR_STACK,
  DEEP_PHOTO,
  fileLike,
  PHOTO,
  reportOn,
  SCAN,
  sessionFor,
  type FileLike,
} from "../testing";
import {
  BRAIN,
  brightness,
  CT_WINDOWS,
  draggedWindow,
  inSteps,
  isSameWindow,
  isSurelyCt,
  lineAround,
  mostBrightness,
  namedWindows,
  NOTHING_FOUND,
  offersCtWindows,
  partOf,
  thresholdChannel,
  valueWith,
  wholeRange,
  widened,
  windowStep,
  withBrightest,
  withDarkest,
  withLevel,
  withWidth,
} from "./contrast";
import { firstState } from "./first";
import type { ChannelLook, LensState } from "./state";

const from = (low: number, high: number): DisplayWindow => ({ low, high });
const scan = fileLike(SCAN);
/** One channel of samples of a type. */
const typed = (dataType: string, slope = 1, intercept = 0): FileLike => ({
  size: [9, 9, 1],
  dataType,
  channels: [{ scale: { slope, intercept } }],
});

describe("the windows of CT", () => {
  it("are those that radiologists read it with, named by the part of the body", () => {
    expect(CT_WINDOWS.map(({ name, window }) => [name, window.low, window.high])).toEqual([
      // Level 40, width 80. Level 80, width 200. Level 35, width 8. Level 40, width 400.
      ["Brain", 0, 80],
      ["Subdural", -20, 180],
      ["Stroke", 31, 39],
      ["Soft tissue", -160, 240],
      // Level 40, width 120. Level 600, width 2800. Level −600, width 1500.
      ["Posterior fossa", -20, 100],
      ["Bone", -800, 2000],
      ["Lung", -1350, 150],
    ]);
    expect(BRAIN).toEqual(from(0, 80));
  });

  it("are offered for patients whose lowest sample is air, as only CT has it", () => {
    const seen = (low: number) => ({ ...NOTHING_FOUND, seen: from(low, 300) });
    const isOffered = (low: number) => offersCtWindows(scan, seen(low));
    expect([-900, -1024, -3024, -3100].map(isOffered)).toEqual([true, true, true, true]);
    // Functional MR, and the phases of MR.
    expect([-899, -500, 0, -3101, -4096].some(isOffered)).toBe(false);
    expect(offersCtWindows(scan, NOTHING_FOUND)).toBe(false);
    expect(offersCtWindows(fileLike(CELLS), seen(-1000))).toBe(false);
  });
});

describe("it is surely CT", () => {
  const isCt = (low: number, high: number, file = scan, found: DisplayWindow | null = null) =>
    isSurelyCt(file, 0, [low, high], found);

  it("only if the lowest and the highest sample are where CT has them", () => {
    expect([isCt(-3100, 300), isCt(-900, 32_000), isCt(-1024, 3071)]).toEqual([true, true, true]);
    expect([isCt(-3101, 300), isCt(-899, 300)]).toEqual([false, false]);
    expect([isCt(-1024, 299), isCt(-1024, 32_001)]).toEqual([false, false]);
  });

  it("only for a patient", () => {
    expect(isCt(-1024, 3071, fileLike({ ...SCAN, isPatient: false }))).toBe(false);
  });

  it("in broken numbers only if much of it is air, so that the window begins there", () => {
    const resampled = fileLike({ ...SCAN, dataType: "float32" });
    expect(isCt(-1023.8, 3071, resampled)).toBe(false);
    expect(isCt(-1023.8, 3071, resampled, from(-1020.5, 1400))).toBe(true);
    // A few samples of functional MR.
    expect(isCt(-1023.8, 3071, resampled, from(-12.5, 1400))).toBe(false);
    expect(isCt(-880, 3071, resampled, from(-1020.5, 1400))).toBe(false);
  });
});

describe("the windows on offer", () => {
  const found = { ...NOTHING_FOUND, auto: from(10, 90), seen: from(0, 100) };
  const names = (file: ReturnType<typeof fileLike>, findings = found) =>
    namedWindows(file, 0, findings, null).map(({ name }) => name);

  it("are those of the whole channel, the one for what is in view and the one in the file", () => {
    expect(namedWindows(fileLike(CELLS), 0, found, from(30, 40))).toEqual([
      { name: "Auto", window: from(10, 90) },
      { name: "Full", window: from(0, 100) },
      { name: "In view", window: from(30, 40) },
      { name: "As in the file", window: from(100, 2000) },
    ]);
    expect(names(scan)).toEqual(["Auto", "Full", "In view"]);
  });

  it("have none for what is in view of a CT, which has its own", () => {
    expect(names(scan, { ...found, seen: from(-1024, 900) })).not.toContain("In view");
    // Before anything was seen, it might be CT.
    const windows = namedWindows(scan, 0, NOTHING_FOUND, null).map(({ window }) => window);
    expect(windows).toEqual([null, null]);
  });

  it("have the one that holds the colours of a picture, if the file has it for all three", () => {
    const inFile = (...windows: (DisplayWindow | null)[]) => {
      const channels = windows.map((window) => ({ window }));
      const offers = namedWindows(fileLike({ ...DEEP_PHOTO, channels }), 0, found, null);
      return offers.find(({ name }) => name === "As in the file")?.window;
    };
    expect(inFile(from(5, 500), from(9, 900), from(7, 700))).toEqual(from(5, 900));
    expect(inFile(from(5, 500), from(9, 900), null)).toBeUndefined();
  });

  it("have the whole range for colours of 8 bits, which other programs show like that", () => {
    const inFile = (like: FileLike) => {
      const offers = namedWindows(fileLike(like), 0, found, null);
      return offers.find(({ name }) => name === "As in the file")?.window;
    };
    const channels = [5, 9, 7].map((low) => ({ window: from(low, 100) }));
    expect(inFile(COLOR_STACK)).toEqual(from(0, 255));
    expect(inFile({ ...PHOTO, times: 2 })).toEqual(from(0, 255));
    expect(inFile({ ...COLOR_STACK, channels })).toEqual(from(5, 100));
    expect(inFile({ ...COLOR_STACK, dataType: "uint16" })).toBeUndefined();
    // Also if they are shown as channels, but not of channels that are something else.
    expect(inFile({ ...PHOTO, semantics: "intensity" })).toEqual(from(0, 255));
    const cells = ["DAPI", "GFP", "TRITC"].map((name) => ({ name }));
    expect(inFile({ ...PHOTO, semantics: "intensity", channels: cells })).toBeUndefined();
  });

  it("are followed by those of CT", () => {
    expect(names(scan, { ...found, seen: from(-1024, 3071) })).toEqual([
      "Auto",
      "Full",
      "Brain",
      "Subdural",
      "Stroke",
      "Soft tissue",
      "Posterior fossa",
      "Bone",
      "Lung",
    ]);
  });

  it("mark the one in use, whatever rounding makes of it", () => {
    expect(isSameWindow(from(0.1 + 0.2, 1), from(0.3, 1))).toBe(true);
    for (const other of [from(0, 81), from(1, 80), null]) {
      expect([isSameWindow(from(0, 80), other), isSameWindow(other, from(0, 80))]).toEqual([
        false,
        false,
      ]);
    }
    // A step of 200 parts of a narrow window far from zero.
    expect(isSameWindow(from(5000, 5000.01), from(5000.00005, 5000.01))).toBe(false);
    expect(isSameWindow(from(5, 5), from(5, 5))).toBe(true);
    expect(isSameWindow(from(5, 5), from(6, 6))).toBe(false);
  });
});

it("remembers the smallest and the largest sample seen", () => {
  expect(widened(null, null)).toBeNull();
  expect(widened(null, from(3, 5))).toEqual(from(3, 5));
  expect(widened(from(3, 5), from(1, 4))).toEqual(from(1, 5));
  expect(widened(from(3, 5), null)).toEqual(from(3, 5));
  expect(widened(from(3, 5), from(4, 9))).toEqual(from(3, 9));
  // Nothing new is the same value, which nobody has to look at again.
  const seen = from(1, 5);
  expect([widened(seen, from(2, 5)), widened(seen, from(1, 4))]).toEqual([seen, seen]);
  expect(widened(seen, from(1, 5))).toBe(seen);
});

describe("the whole range", () => {
  it.each<[string, number, number]>([
    ["bool", 0, 1],
    ["uint8", 0, 255],
    ["int8", -128, 127],
    ["uint16", 0, 65_535],
    ["int16", -32_768, 32_767],
    ["uint32", 0, 4_294_967_295],
    ["int32", -2_147_483_648, 2_147_483_647],
    ["float32", 0, 1],
  ])("of %s goes from %i to %i", (dataType, low, high) => {
    expect(wholeRange(fileLike(typed(dataType)), 0)).toEqual(from(low, high));
  });

  it("is in the values of the file", () => {
    expect(wholeRange(fileLike(typed("int16", 1, -1024)), 0)).toEqual(from(-33_792, 31_743));
    // 10 − 2 · 255 and 10 − 2 · 0
    expect(wholeRange(fileLike(typed("uint8", -2, 10)), 0)).toEqual(from(-500, 10));
  });
});

describe("a window set by hand", () => {
  const window = from(100, 200);

  it("takes the other end along if one is moved past it", () => {
    expect(withDarkest(window, 150)).toEqual(from(150, 200));
    expect(withDarkest(window, 250)).toEqual(from(250, 250));
    expect(withBrightest(window, 150)).toEqual(from(100, 150));
    expect(withBrightest(window, 50)).toEqual(from(50, 50));
  });

  it("keeps its width when its level is moved, and its level when its width is", () => {
    expect(withLevel(window, 40)).toEqual(from(-10, 90));
    expect(withWidth(window, 20)).toEqual(from(140, 160));
    expect(withWidth(window, -20)).toEqual(from(150, 150));
  });

  it("goes in steps of 1 for whole numbers, else in round parts of its width", () => {
    const float = fileLike(typed("float32"));
    expect(windowStep(scan, 0, from(0, 80))).toBe(1);
    expect(windowStep(float, 0, from(0, 1))).toBe(0.001);
    expect(windowStep(float, 0, from(0, 3000))).toBe(10);
    // Without a width the value says in which steps to go on.
    expect(windowStep(float, 0, from(0.004, 0.004))).toBe(0.00001);
    expect(windowStep(float, 0, from(-0.004, -0.004))).toBe(0.00001);
    expect(windowStep(float, 0, from(0, 0))).toBe(1);
    expect(inSteps(scan, 0, from(48.4 - 58.7845, 48.4 + 58.7845))).toEqual(from(-10, 107));
    expect(inSteps(float, 0, from(0.012345, 0.98765))).toEqual(from(0.012, 0.988));
  });
});

describe("a drag over the picture", () => {
  const seen = from(0, 1000);
  const close = ({ low, high }: DisplayWindow, [wantedLow, wantedHigh]: number[]) => {
    expect(low).toBeCloseTo(wantedLow, 6);
    expect(high).toBeCloseTo(wantedHigh, 6);
  };

  it("to the right makes the window wider, around the same level", () => {
    // 200 pixels are once the base of the natural logarithm, 2.71828…
    close(draggedWindow(from(0, 100), seen, { right: 200, up: 0 }), [-85.9140914, 185.9140914]);
    close(draggedWindow(from(0, 100), seen, { right: -200, up: 0 }), [31.6060279, 68.3939721]);
  });

  it("up makes the picture brighter, by its own width in 200 pixels", () => {
    close(draggedWindow(from(0, 100), seen, { right: 0, up: 200 }), [-100, 0]);
    close(draggedWindow(from(0, 100), seen, { right: 0, up: -100 }), [50, 150]);
  });

  it("back to its beginning brings the first window back", () => {
    close(draggedWindow(from(12, 34), seen, { right: 0, up: 0 }), [12, 34]);
  });

  it("opens a window without a width again, and faster where the values are larger", () => {
    const opened = (value: number, all: DisplayWindow | null) => {
      const { low, high } = draggedWindow(from(value, value), all, { right: 1300, up: 0 });
      return high - low;
    };
    // To all values with two drags across the stage.
    expect(opened(5, seen)).toBeGreaterThan(1000);
    expect(opened(5, seen) / opened(5, from(0, 10))).toBeCloseTo(100, 6);
    // If nothing else is known, the value itself says how large they are.
    for (const all of [null, from(5, 5)]) {
      expect(opened(-5000, null) / opened(5, all)).toBeCloseTo(1000, 6);
    }
    expect(opened(0, from(0, 0))).toBeGreaterThan(0);
  });
});

describe("the line of the histogram", () => {
  it("shows the window and half its width on either side", () => {
    expect(lineAround(from(0, 80), from(-1024, 3071))).toEqual(from(-40, 120));
    expect(lineAround(from(0, 80), null)).toEqual(from(-40, 120));
  });

  it("ends where the samples end", () => {
    expect(lineAround(from(0, 80), from(-10, 90))).toEqual(from(-10, 90));
    expect(lineAround(from(0, 80), from(0, 80))).toEqual(from(0, 80));
    expect(lineAround(from(0.25, 0.5), from(0, 0.5))).toEqual(from(0.125, 0.5));
  });

  it("holds the whole window, also where it goes beyond the samples", () => {
    expect(lineAround(from(0, 65_535), from(100, 2000))).toEqual(from(0, 65_535));
    expect(lineAround(from(3000, 4000), from(100, 2000))).toEqual(from(2500, 4000));
  });

  it("has a length, so that both handles can be taken hold of", () => {
    expect(lineAround(from(500, 500), from(0, 1000))).toEqual(from(0, 1000));
    expect(lineAround(from(5, 5), from(0, 5))).toEqual(from(2.5, 5));
    expect(lineAround(from(5, 5), from(5, 5))).toEqual(from(4.5, 5.5));
    expect(lineAround(from(5, 5), null)).toEqual(from(4.5, 5.5));
  });
});

const look = (window: DisplayWindow | null, gamma = 1, invert = false): ChannelLook => ({
  window,
  gamma,
  invert,
  isProvisional: false,
  isChosen: false,
  color: { map: "gray" },
  isMask: false,
  threshold: null,
});

describe("the brightness of a value", () => {
  const all = from(0, 100);

  it("goes from 0 at the darkest to 1 at the brightest, and no further", () => {
    expect([-5, 0, 25, 100, 900].map((value) => brightness(look(all), value))).toEqual([
      0, 0, 0.25, 1, 1,
    ]);
  });

  it("follows gamma, then the negative, as the engine draws it", () => {
    // The square roots of 0.25 and 0.16.
    expect(brightness(look(all, 2), 25)).toBeCloseTo(0.5, 12);
    expect(brightness(look(all, 2, true), 16)).toBeCloseTo(0.6, 12);
  });

  it("is all or nothing in a window without a width: 1 only above it", () => {
    const threshold = look(from(5, 5));
    expect([4, 5, 5.01].map((value) => brightness(threshold, value))).toEqual([0, 0, 1]);
    expect(brightness(look(from(5, 5), 1, true), 5)).toBe(1);
  });

  it("leads back to the value", () => {
    expect(valueWith(look(from(200, 600)), 0.25)).toBeCloseTo(300, 9);
    expect(valueWith(look(all, 2), 0.5)).toBeCloseTo(25, 9);
    expect(valueWith(look(all, 2, true), 0.6)).toBeCloseTo(16, 9);
    expect(valueWith(look(from(5, 5)), 0.7)).toBe(5);
  });

  it("is 0 as long as there is no window", () => {
    expect([brightness(look(null), 5), valueWith(look(null), 0.5)]).toEqual([0, 0]);
  });
});

describe("a threshold of a volume", () => {
  const stateOf = (like: FileLike, shown: number[], looks: ChannelLook[]): LensState => ({
    ...firstState(fileLike(like)),
    shown,
    channels: looks,
  });
  const channelOf = (like: FileLike, shown: number[], looks: ChannelLook[]) =>
    thresholdChannel(fileLike(like), stateOf(like, shown, looks));
  const one = look(from(200, 600));

  it("is a value of the file while one channel is shown", () => {
    expect(channelOf(SCAN, [0], [one])).toBe(0);
    expect(channelOf(CELLS, [2], [one, one, one, one])).toBe(2);
  });

  it("is a value of the three colours of a picture, which share a window", () => {
    expect(channelOf(COLOR_STACK, [0, 1, 2], [one, one, one])).toBe(0);
    const unknown = look(null);
    expect(channelOf(COLOR_STACK, [0, 1, 2], [unknown, unknown, unknown])).toBeNull();
  });

  it("is a part of the brightness with several, with a negative, and without a window", () => {
    expect(channelOf(CELLS, [0, 1], [one, one, one, one])).toBeNull();
    expect(channelOf(SCAN, [0], [look(from(200, 600), 1, true)])).toBeNull();
    expect(channelOf(SCAN, [0], [look(null)])).toBeNull();
  });

  it("stays at its value when the contrast changes", () => {
    const at = (window: DisplayWindow) =>
      partOf(stateOf(SCAN, [0], [look(window)]), { channel: 0, value: 300 });
    // A quarter of the way from 200 to 600, half of the way from 200 to 400, and beside both.
    expect(at(from(200, 600))).toBeCloseTo(0.25, 12);
    expect(at(from(200, 400))).toBeCloseTo(0.5, 12);
    expect([at(from(400, 600)), at(from(0, 200))]).toEqual([0, 1]);
  });

  it("is what was set if it is a part", () => {
    expect(partOf(stateOf(SCAN, [0], [one]), { part: 0.4 })).toBe(0.4);
  });

  it("is compared with the brightest sample there may be, of any channel", () => {
    const [report] = reportOn(sessionFor(CELLS).session).viewports;
    const most = (looks: ChannelLook[], ranges: ChannelReport["range"][]) => {
      const parts = ranges.map((range, channel) => ({ ...report.channels[channel], range }));
      return mostBrightness(stateOf(CELLS, [0, 1], looks), parts);
    };
    const dark = look(from(0, 1000));
    expect(most([one, dark], [[0, 300], [100, 400]])).toBeCloseTo(0.4, 12);
    expect(most([one, dark], [[0, 500], [100, 400]])).toBeCloseTo(0.75, 12);
    // In a negative the smallest one is the brightest.
    expect(most([look(from(0, 1000), 1, true)], [[100, 900]])).toBeCloseTo(0.9, 12);
    // A channel without a value in sight says nothing.
    expect(most([one, dark], [null, [100, 400]])).toBeCloseTo(0.4, 12);
    expect(most([one, dark], [null, null])).toBeNull();
    expect(most([one, look(null)], [[0, 300], [100, 400]])).toBeNull();
  });
});
