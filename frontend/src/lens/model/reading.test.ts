import { describe, expect, it } from "vitest";
import type { SampleValue, Vec3 } from "../engine/protocol";
import { CELLS, fileLike, GUESSED, ORGANS, PHOTO, SCAN, STAINS, type FileLike } from "../testing";
import { copiedText, positionText, valueText } from "./reading";

const at = (like: FileLike, sample: Vec3) => positionText(fileLike(like), sample);

/** The first sample lies 128 mm to the right, 128 mm to the front and 100 mm to the feet. From
 * there x runs to the left, y to the back and z to the head. */
const PATIENT: FileLike = {
  ...SCAN,
  indexToWorld: [-0.5, 0, 0, 0, -0.5, 0, 0, 0, 5, 128, 128, -100],
};

describe("a position", () => {
  it("is in the unit of the file, from the middle of the first sample", () => {
    expect(at(CELLS, [0, 0, 0])).toBe("0.0, 0.0, 0.0 µm");
    expect(at(CELLS, [512, 300, 42])).toBe("51.2, 30.0, 21.0 µm");
  });

  it("is where the file puts it", () => {
    const indexToWorld = [0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.5, 1000, -20, 7];
    expect(at({ ...CELLS, indexToWorld }, [0, 0, 0])).toBe("1000.0, -20.0, 7.0 µm");
  });

  it("is the sample where the file has no spacing", () => {
    expect(at(PHOTO, [512, 300, 0])).toBe("512, 300 px");
    expect(at({ size: [64, 64, 64] }, [5, 6, 7])).toBe("5, 6, 7 voxels");
    // This one has a place, but in no unit.
    const indexToWorld = [1, 0, 0, 0, 1, 0, 0, 0, 1, 100, 50, 0];
    expect(at({ size: [64, 64, 1], indexToWorld }, [5, 6, 0])).toBe("5, 6 px");
  });

  it("has a number for each axis with more than one sample", () => {
    expect(at(STAINS, [257, 150, 0])).toBe("128.5, 75.0 µm");
    const across: FileLike = { size: [1, 512, 300], spacing: [1, 0.5, 0.5], unit: "µm" };
    expect(at(across, [0, 100, 30])).toBe("50.0, 15.0 µm");
  });

  it("counts the planes as the slider does if nobody knows how far apart they are", () => {
    expect(at(GUESSED, [10, 20, 2])).toBe("6.5, 13.0 µm, Z 3");
  });
});

describe("a position in a patient", () => {
  it("says on which side it lies, and how far", () => {
    // 128 − 281 / 2, 128 − 346 / 2 and 5 · 24 − 100: to the left, to the back, to the head.
    expect(at(PATIENT, [281, 346, 24])).toBe("L 12.5  P 45.0  S 20.0 mm");
    expect(at(PATIENT, [231, 166, 16])).toBe("R 12.5  A 45.0  I 20.0 mm");
  });

  it("also counts from the middle of the patient where the file names no unit", () => {
    const indexToWorld = [-1, 0, 0, 0, -1, 0, 0, 0, 1, 32, 32, -32];
    const like: FileLike = { size: [64, 64, 64], isPatient: true, indexToWorld };
    expect(at(like, [0, 40, 32])).toBe("R 32  P 8  S 0 voxels");
  });

  it("has no side that only rounding gives it", () => {
    expect(at(PATIENT, [256, 256, 20])).toBe("R 0.0  A 0.0  S 0.0 mm");
    const indexToWorld = [-0.5, 0, 0, 0, -0.5, 0, 0, 0, 5, -0.04, 0.04, -0.04];
    expect(at({ ...SCAN, indexToWorld }, [0, 0, 0])).toBe("R 0.0  A 0.0  S 0.0 mm");
  });
});

describe("a position has as many digits as tell two neighbours apart", () => {
  it("where the axes of the file lie askew", () => {
    // Turned by 53 degrees: the next sample is 0.6 further along one axis and 0.8 along the other.
    const turned = [0.6, 0.8, 0, -0.8, 0.6, 0, 0, 0, 1, -0.4, -0.4, 0];
    const like: FileLike = { size: [9, 9, 1], indexToWorld: turned, unit: "mm" };
    expect(at(like, [0, 0, 0])).toBe("-0.4, -0.4 mm");
    expect(at(like, [1, 0, 0])).toBe("0.2, 0.4 mm");
  });

  it.each<[string, FileLike]>([
    [
      "a scan of a head whose slices are tilted by 29 degrees",
      {
        ...SCAN,
        size: [430, 430, 34],
        indexToWorld: [
          -0.4885675, 0, 0,
          0, 0.42826563, 0.23513144,
          0, -2.4063375, 4.3828745,
          105, -80, -60,
        ],
      },
    ],
    [
      "a scan whose middle is between two samples",
      { ...SCAN, indexToWorld: [0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1, -25.55, -25.55, -1.95] },
    ],
    [
      "cells whose spacing has many digits",
      { ...CELLS, indexToWorld: [0.0651, 0, 0, 0, 0.0651, 0, 0, 0, 0.29, -33.3, 12.34, 0] },
    ],
  ])("anywhere in %s", (_, like) => {
    const file = fileLike(like);
    for (const axis of [0, 1, 2] as const) {
      const words = Array.from({ length: file.size[axis] }, (_, sample) => {
        const place: Vec3 = [3, 4, 5];
        place[axis] = sample;
        return positionText(file, place);
      });
      expect(new Set(words).size).toBe(file.size[axis]);
    }
  });
});

const sample = (code: string | null, physical = code === null ? null : Number(code)) =>
  ({ code, physical }) as SampleValue;

describe("a value", () => {
  const read = (like: FileLike, value: SampleValue) => valueText(fileLike(like), 0, value);
  const one = (dataType: string, slope = 1, intercept = 0): FileLike => ({
    size: [9, 9, 1],
    dataType,
    channels: [{ scale: { slope, intercept } }],
  });

  it("is the number in the file, with a unit only if the file names one", () => {
    expect(read(one("uint8"), sample("37"))).toBe("37");
    expect(read(SCAN, sample("-1024"))).toBe("-1024 HU");
    expect(read(ORGANS, sample("17"))).toBe("Label 17");
  });

  it("or says that there is none", () => {
    expect(read(SCAN, sample(null))).toBe("No data");
    expect(read(ORGANS, sample("0"))).toBe("Label 0");
  });

  it("keeps all digits of a whole number, also those that a number of the browser has not", () => {
    // 2 ** 53 + 1. As a number it is 2 ** 53.
    expect(read(one("int64"), sample("9007199254740993"))).toBe("9007199254740993");
    const labels: FileLike = { ...one("uint64"), semantics: "labels" };
    expect(read(labels, sample("18446744073709551615"))).toBe("Label 18446744073709551615");
  });

  it("has six digits if it is not whole", () => {
    expect(read(one("float32"), sample("0.12345679", 0.12345679104328156))).toBe("0.123457");
    expect(read(one("float32"), sample("0.1", 0.10000000149011612))).toBe("0.1");
    expect(read(one("float64"), sample("-1024.4321"))).toBe("-1024.43");
  });

  it("is scaled as the file says", () => {
    expect(read(one("int16", 0.5, 10), sample("75", 47.5))).toBe("47.5");
    expect(read(one("int16", 0.1), sample("3", 3 * 0.1))).toBe("0.3");
    expect(read(one("int16", 1, -1024), sample("1064", 40))).toBe("40");
    expect(read(one("int16", 2), sample("20", 40))).toBe("40");
  });

  it("is 0 where the file means 0, and not what calculating leaves", () => {
    const celsius = one("uint16", 0.01, -273.15);
    const at = (code: number) => sample(String(code), 0.01 * code - 273.15);
    const values = [27315, 27314, 65535].map((code) => read(celsius, at(code)));
    expect(values).toEqual(["0", "-0.01", "382.2"]);
    const copied = copiedText(fileLike(celsius), {
      sample: [0, 0, 0],
      time: 0,
      across: 2,
      values: [27315, 27314].map((code) => ({ channel: 0, value: at(code) })),
    });
    expect(copied).toBe("x 0, y 0 (from 0) · 0 · -0.01");
  });

  it("of a thick slice says where it is, counted from 1", () => {
    expect(valueText(fileLike(one("uint8")), 0, sample("310"), 45)).toBe("310, slice 46");
  });
});

describe("a line for a notebook", () => {
  const cells: FileLike = {
    size: [1024, 1024, 96],
    spacing: [0.25, 0.25, 1],
    unit: "µm",
    times: 12,
    channels: [{ name: "DAPI" }, { name: "GFP" }, {}],
  };
  const place = { sample: [512, 300, 42] as Vec3, time: 11, across: 2 as const };

  it("counts samples from 0 and names the channels", () => {
    const values = [{ channel: 1, value: sample("412") }];
    expect(copiedText(fileLike(cells), { ...place, values })).toBe(
      "x 512, y 300, z 42, t 11 (from 0) · 128.0, 75.0, 42.0 µm · GFP (c 1) 412",
    );
    const all = [{ channel: 0, value: null }, ...values, { channel: 2, value: sample(null) }];
    expect(copiedText(fileLike(cells), { ...place, values: all })).toMatch(
      / · DAPI \(c 0\) not loaded · GFP \(c 1\) 412 · Channel 3 \(c 2\) No data$/,
    );
  });

  it("begins with the well and the field in a plate", () => {
    const fields = [{ path: "B/12/0" }, { path: "B/12/1" }];
    const plate = { rows: ["B"], columns: ["12"], wells: ["B/12"], fields };
    const read = { sample: [5, 7, 0] as Vec3, time: 0, across: 2 as const, values: [] };
    const file = fileLike({ size: [9, 9, 1], plate });
    expect(copiedText(file, read, "B/12/1")).toBe("B12, field 2 · x 5, y 7 (from 0)");
  });

  it("leaves out what the file does not have", () => {
    const line = (like: Partial<FileLike> = {}) =>
      copiedText(fileLike({ size: [1600, 900, 1], dataType: "uint8", ...like }), {
        sample: [512, 300, 0],
        time: 0,
        across: 2,
        values: [{ channel: 0, value: sample("37") }],
      });
    expect(line()).toBe("x 512, y 300 (from 0) · 37");
    expect(line({ times: 2 })).toBe("x 512, y 300, t 0 (from 0) · 37");
    expect(line({ channels: [{}, {}] })).toBe("x 512, y 300 (from 0) · Channel 1 (c 0) 37");
  });

  it("has no distance that is a guess", () => {
    const values = [{ channel: 0, value: sample("9") }];
    const read = { sample: [10, 20, 2] as Vec3, time: 0, across: 2 as const, values };
    expect(copiedText(fileLike(GUESSED), read)).toBe(
      "x 10, y 20, z 2 (from 0) · 6.5, 13.0 µm · 9",
    );
  });

  it("has all digits", () => {
    const file = fileLike({
      size: [512, 512, 1],
      spacing: [0.0651, 0.0651, 1],
      unit: "µm",
      dataType: "float32",
    });
    const values = [{ channel: 0, value: sample("0.12345679", 0.12345679104328156) }];
    expect(copiedText(file, { sample: [5, 100, 0], time: 0, across: 2, values })).toBe(
      "x 5, y 100 (from 0) · 0.3255, 6.51 µm · 0.12345679",
    );
    const channels = [{ scale: { slope: 0.0001, intercept: 0 } }];
    const scaled = fileLike({ size: [9, 9, 1], dataType: "int32", channels });
    const value = sample("123456789", 12345.6789);
    const read = { sample: [5, 6, 0] as Vec3, time: 0, across: 2 as const };
    expect(copiedText(scaled, { ...read, values: [{ channel: 0, value }] })).toBe(
      "x 5, y 6 (from 0) · 12345.6789",
    );
  });

  it("says for a patient on which side the place is", () => {
    const values = [{ channel: 0, value: sample("40") }];
    const read = { sample: [281, 346, 24] as Vec3, time: 0, across: 2 as const, values };
    expect(copiedText(fileLike(PATIENT), read)).toBe(
      "x 281, y 346, z 24 (from 0) · L 12.5  P 45.0  S 20.0 mm · 40 HU",
    );
  });

  it("says from which slices of a thick one a value comes", () => {
    const file = fileLike({ size: [64, 64, 64] });
    const line = (projection: "maximum" | "mean", value: SampleValue, slice?: number) =>
      copiedText(file, {
        sample: [1, 2, 42],
        time: 0,
        across: 2,
        thick: { first: 41, count: 4, projection },
        values: [{ channel: 0, value, slice }],
      });
    expect(line("maximum", sample("310"), 44)).toBe("x 1, y 2, z 42 (from 0) · 310 (z 44)");
    expect(line("mean", sample("0.333333", 1 / 3))).toBe(
      "x 1, y 2, z 42 (from 0) · 0.333333333333 (average of z 41 to 44)",
    );
    expect(line("maximum", sample(null))).toBe("x 1, y 2, z 42 (from 0) · No data");
    expect(line("mean", sample(null))).toMatch(/ · No data \(average of z 41 to 44\)$/);
  });
});
