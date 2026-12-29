import { describe, expect, it } from "vitest";
import { CELLS, COLOR_STACK, DEEP_PHOTO, fileLike, SCAN, type FileLike } from "../examples";
import { firstState } from "./first";
import type { ChannelLook } from "./state";
import { kindsOf, toneOf, withTones, type Tone } from "./tone";

const kindsLike = (like: FileLike) => kindsOf(fileLike(like));
const STACK: FileLike = { size: [100, 80, 20], channels: [{ name: "GFP" }] };

describe("channels of several files belong together", () => {
  it("if they have the same name, wherever they stand and however it is written", () => {
    const [gfp] = kindsLike(STACK);
    expect(kindsLike({ ...STACK, channels: [{ name: "DAPI" }, { name: " gfp " }] })[1]).toBe(gfp);
    expect(kindsLike({ ...STACK, channels: [{ name: "DAPI" }] })).not.toContain(gfp);
  });

  it("if they have no name and the same place among those without one", () => {
    const [one, other] = kindsLike({ ...STACK, channels: [{}, {}] });
    expect(one).not.toBe(other);
    const channels = [{ name: "GFP" }, {}, { name: " " }];
    expect(kindsLike({ ...STACK, channels }).slice(1)).toEqual([one, other]);
  });

  it("if their values are of the same unit, or without one of the same type", () => {
    const [plain] = kindsLike(STACK);
    expect(kindsLike({ ...STACK, dataType: "uint8" })[0]).not.toBe(plain);
    const inUnits = (dataType: string, unit: string) =>
      kindsLike({ ...STACK, dataType, channels: [{ name: "GFP", unit }] })[0];
    expect(inUnits("int16", "HU")).toBe(inUnits("float32", "HU"));
    expect(inUnits("int16", "HU")).not.toBe(inUnits("int16", "Bq/ml"));
  });

  it("if 0 is white in both or in neither", () => {
    const file = fileLike(STACK);
    const { info } = file.opened;
    const channels = info.channels.map((channel) => ({ ...channel, invert: true }));
    const film = { ...file, opened: { ...file.opened, info: { ...info, channels } } };
    expect(kindsOf(film)).toHaveLength(1);
    expect(kindsOf(film)).not.toEqual(kindsOf(file));
  });

  it("but never colours of a picture and anything else, whatever they are called", () => {
    const colors = kindsLike(DEEP_PHOTO);
    const nameless: FileLike = { ...DEEP_PHOTO, channels: [{}, {}, {}] };
    expect(kindsLike(nameless)).toEqual(colors);
    const channels = kindsLike({ ...nameless, semantics: "intensity" });
    expect(colors.filter((kind) => channels.includes(kind))).toEqual([]);
    expect(kindsLike(COLOR_STACK)).not.toEqual(colors);
  });
});

describe("a tone", () => {
  const tone: Tone = {
    window: { low: 5, high: 6 },
    isProvisional: false,
    isChosen: true,
    gamma: 2,
    invert: true,
    isMask: false,
    threshold: null,
    color: { map: "magma" },
  };
  const given = (like: FileLike) => {
    const file = fileLike(like);
    const tones = new Map(kindsOf(file).map((kind) => [kind, tone]));
    return withTones({ tones, hasMarks: true })(firstState(file), file).channels;
  };

  it("is the window, Gamma, Negative and, in a file with one channel, its colour", () => {
    expect(given(SCAN)[0]).toEqual(tone);
    const [dapi] = given(CELLS);
    expect(dapi).toEqual({ ...tone, color: { solid: "#0000ff" } });
    expect(toneOf(fileLike(CELLS), dapi)).not.toHaveProperty("color");
  });

  it("is for channels of its kind, and the others stay as they are", () => {
    const file = fileLike(CELLS);
    const state = firstState(file);
    const [, gfp] = kindsOf(file);
    const { channels } = withTones({ tones: new Map([[gfp, tone]]), hasMarks: false })(state, file);
    expect(channels[1].window).toEqual({ low: 5, high: 6 });
    const others = (all: ChannelLook[]) => all.filter((_, channel) => channel !== 1);
    expect(others(channels)).toEqual(others(state.channels));
  });
});
