import { describe, expect, it } from "vitest";
import { CELLS, fileLike, ORGANS, PHOTO, SCAN, type FileLike } from "../testing";
import { firstState } from "./first";
import {
  asDrawn,
  canBeMask,
  codeOf,
  followSaved,
  leaveMask,
  maskWindow,
  openSaved,
  savedValue,
  setThreshold,
  takeSaved,
  thresholdOf,
  valueOf,
} from "./mask";
import type { SavedMask } from "./savedMasks";
import { all, chooseView, setDrawing, setLook, setSlice, setVolume, toggleChannel } from "./state";
import { toView } from "./view";

/** A CT whose numbers begin at air. */
const HEAD: FileLike = {
  ...SCAN,
  channels: [{ unit: "HU", scale: { slope: 1, intercept: -1024 } }],
};
const entry = (t: number, code: number, change: Partial<SavedMask> = {}): SavedMask => ({
  revision: 1,
  channel: 0,
  t,
  render_mode: "mask",
  threshold_method: "manual",
  threshold_value: code,
  threshold_foreground: "above",
  threshold_provenance: {
    method: "otsu-256-v1",
    value: 77,
    domain: "raw",
    foreground: "above",
    channel: 0,
    t,
    sample_scope: "volume",
    sample_count: 100,
    sampling_algorithm: "scalar-profile-otsu-256-v1",
    sampling_strategy: "exact",
    z_samples: [0, 1],
    source_sha256: "a".repeat(64),
    bins: 256,
  },
  ...change,
});

describe("the number that is compared", () => {
  it.each<[string, FileLike, number, number]>([
    ["is whole where the file has whole numbers", SCAN, 120.9, 120],
    ["also below zero", SCAN, -98.1, -99],
    ["may be one less than the type has, and then all belongs to the mask", SCAN, -1e9, -32_769],
    ["ends where the type ends", { ...SCAN, dataType: "uint8" }, 999, 255],
    ["is a stored one, whatever values stand for it", HEAD, 276, 1300],
    ["is one that the file can hold", { ...SCAN, dataType: "float32" }, 0.1, Math.fround(0.1)],
    ["has all digits where the file has them", { ...SCAN, dataType: "float64" }, 0.1, 0.1],
    ["never leaves the exact numbers", { ...SCAN, dataType: "uint64" }, 2 ** 60, 2 ** 53 - 1],
  ])("%s", (_, like, value, code) => {
    expect(codeOf(fileLike(like), 0, value)).toBe(code);
  });

  it("comes back from its value, in steps of any size", () => {
    for (const slope of [0.1, 0.01, 1 / 3, 1.7e-5, 1234.5]) {
      const file = fileLike({ ...SCAN, channels: [{ scale: { slope, intercept: -273.15 } }] });
      for (const code of [-32_769, -1000, -1, 0, 1, 7, 299, 32_767]) {
        expect(codeOf(file, 0, valueOf(file, 0, code))).toBe(code);
      }
    }
  });
});

describe("the window of a mask", () => {
  it("has no width and lies between a stored number and the next one", () => {
    expect(maskWindow(fileLike(HEAD), 0, 276)).toEqual({ low: 276.5, high: 276.5 });
    const floats = fileLike({ ...SCAN, dataType: "float32" });
    const { low, high } = maskWindow(floats, 0, 0.1);
    const next = Math.fround(0.1) + 2 ** -27;
    expect([low === high, low > Math.fround(0.1), low < next]).toEqual([true, true, true]);
    expect(maskWindow(floats, 0, 0)).toEqual({ low: 0, high: 0 });
  });
});

describe("a channel can be a mask", () => {
  it("unless it holds names or the colours of a picture, or its values fall", () => {
    const falling = { ...SCAN, channels: [{ scale: { slope: -1, intercept: 0 } }] };
    const files = [SCAN, CELLS, ORGANS, PHOTO, falling].map(fileLike);
    const found = files.map((file) => canBeMask(file, 0));
    expect(found).toEqual([true, true, false, false, false]);
  });
});

describe("a mask", () => {
  const file = fileLike(SCAN);
  const first = firstState(file);
  const viewOf = (state: typeof first) => toView(file, state, "neurological");

  it("is drawn without anything between inside and outside", () => {
    const looks = all(
      setLook(0, { gamma: 2, invert: true }),
      setDrawing({ isSmooth: true }),
      setVolume({ mode: "maximum" }),
      setThreshold(0, 100),
    );
    const view = viewOf(looks(first, file));
    expect(view.channels?.[0]).toMatchObject({
      window: { low: 100.5, high: 100.5 },
      gamma: 1,
      invert: false,
    });
    expect(view.interpolation).toBe("nearest");
    expect(view.volume).toMatchObject({ mode: "surface", surface: 0.5, interpolation: "nearest" });
  });

  it("leaves everything as it was set for when all values are shown again", () => {
    const set = all(setLook(0, { gamma: 2 }), setDrawing({ isSmooth: true }))(first, file);
    const masked = setThreshold(0, 100)(set, file);
    const back = leaveMask(0)(masked, file);
    expect(viewOf(back)).toEqual(viewOf(set));
    // And its threshold is there when it is a mask once more.
    expect(thresholdOf(file, back, 0)).toBe(100);
  });

  it("does not decide how channels beside it look in a volume", () => {
    const cells = fileLike(CELLS);
    const change = all(setVolume({ mode: "maximum" }), setThreshold(1, 300));
    const state = change(firstState(cells), cells);
    expect(asDrawn(cells, state).volume.mode).toBe("maximum");
    const alone = all(toggleChannel(0), toggleChannel(2))(state, cells);
    expect(asDrawn(cells, alone).volume.mode).toBe("surface");
  });
});

describe("what is saved with the file", () => {
  const file = fileLike(CELLS);
  const first = firstState(file);

  it("is seen when it is opened, and only by those who have not chosen yet", () => {
    const saved = [entry(0, 1310)];
    const opened = openSaved(saved)(first, file);
    expect(opened.channels[0]).toMatchObject({ isMask: true, threshold: "saved" });
    expect(opened.channels[1]).toMatchObject({ isMask: false, threshold: null });
    // Which channels are shown is not part of it.
    expect(opened.shown).toEqual(first.shown);
    const own = setThreshold(0, 500)(first, file);
    expect(openSaved(saved)(own, file).channels[0]).toMatchObject({ isMask: true, threshold: 500 });
    const back = leaveMask(0)(opened, file);
    expect(openSaved(saved)(back, file).channels[0].isMask).toBe(false);
  });

  it("is nothing if the previous viewer has saved that it is not a mask", () => {
    const intensity = entry(0, 1310, { render_mode: "intensity" });
    const saved = [intensity, entry(1, 9, { render_mode: "auto" })];
    const opened = openSaved(saved)(first, file);
    expect(opened.channels[0].isMask).toBe(false);
    expect(savedValue(file, opened, 0)).toBeNull();
  });

  it("is no mask any more once somebody has taken it away", () => {
    const opened = openSaved([entry(0, 1310)])(first, file);
    const again = openSaved([entry(0, 77, { render_mode: "auto", revision: 2 })])(opened, file);
    expect(again.channels[0]).toMatchObject({ isMask: false, threshold: null });
  });

  it("holds from its time point to the next one, and the first also before", () => {
    const saved = [entry(7, 700), entry(3, 300)];
    const opened = openSaved(saved)(first, file);
    const at = (time: number) =>
      thresholdOf(file, { ...opened, time }, 0);
    expect([0, 2, 3, 6, 7, 11].map(at)).toEqual([300, 300, 300, 300, 700, 700]);
    // A threshold that somebody has set holds for all of them.
    const own = setThreshold(0, 500)(opened, file);
    expect([0, 11].map((time) => thresholdOf(file, { ...own, time }, 0))).toEqual([500, 500]);
  });

  it("does not change what somebody looks at when it changes", () => {
    const opened = openSaved([entry(0, 1310)])(first, file);
    const [other] = [takeSaved(0, [entry(0, 900, { revision: 2 })])(opened, file)];
    expect(thresholdOf(file, other, 0)).toBe(1310);
    expect(savedValue(file, other, 0)).toEqual({ value: 900, isInUse: false });
    const used = followSaved(0)(other, file);
    expect(savedValue(file, used, 0)).toEqual({ value: 900, isInUse: true });
  });
});

it("a mask stays while somebody goes through the slices and the views", () => {
  const file = fileLike(SCAN);
  const change = all(setThreshold(0, 100), chooseView("volume"), setSlice(2, 5));
  const { channels } = change(firstState(file), file);
  expect(channels[0]).toMatchObject({ isMask: true, threshold: 100 });
});
