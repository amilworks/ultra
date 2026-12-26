import { describe, expect, it } from "vitest";
import { fileLike } from "../testing";
import { pictureBeside } from "./pictures";

const FLAT = { size: [9, 9, 1] as [number, number, number] };
const next = { step: 1, isInWell: false } as const;
const previous = { step: -1, isInWell: false } as const;
const nextField = { step: 1, isInWell: true } as const;

describe("the next picture", () => {
  const plate = fileLike({
    ...FLAT,
    plate: {
      rows: ["A"],
      columns: ["1", "2", "3"],
      wells: ["A/1", "A/2", "A/3"],
      fields: [{ path: "A/1/0" }, { path: "A/1/1" }],
    },
  });
  const at = (asked: string, lost: string[] = []) => {
    return { open: "A/1/0", asked, lost: new Set(lost) };
  };

  it("of a plate is the same field of the next well, or with Shift the next field", () => {
    expect(pictureBeside(plate, at("A/1/0"), next)).toEqual({ path: "A/2/0", spoken: "Well A2" });
    const second = { path: "A/1/1", spoken: "Field 2 of 2" };
    expect(pictureBeside(plate, at("A/1/0"), nextField)).toEqual(second);
    expect(pictureBeside(plate, at("A/1/1"), nextField)).toBeNull();
  });

  it("is counted from the one that was asked for last, and passes what could not be opened", () => {
    expect(pictureBeside(plate, at("A/2/0"), next)?.path).toBe("A/3/0");
    expect(pictureBeside(plate, at("A/1/0", ["A/2/0"]), next)?.path).toBe("A/3/0");
    expect(pictureBeside(plate, at("A/3/0"), next)).toBeNull();
    expect(pictureBeside(plate, at("A/2/0"), nextField)?.path).toBe("A/2/1");
  });

  it("of any other store is the next one in its list", () => {
    const images = [{ path: "0", name: "Lung" }, { path: "1", name: null }];
    const store = fileLike({ ...FLAT, images });
    const from = (asked: string) => ({ open: "0", asked, lost: new Set<string>() });
    expect(pictureBeside(store, from("0"), next)).toEqual({ path: "1", spoken: "Picture 1" });
    const lung = { path: "0", spoken: "Picture Lung" };
    expect(pictureBeside(store, from("1"), previous)).toEqual(lung);
    expect(pictureBeside(store, from("1"), next)).toBeNull();
    expect(pictureBeside(store, from("0"), nextField)).toBeNull();
    const only = { open: "", asked: "", lost: new Set<string>() };
    expect(pictureBeside(fileLike(FLAT), only, next)).toBeNull();
  });
});
