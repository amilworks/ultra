import { describe, expect, it } from "vitest";
import {
  acquisitionsIn,
  beside,
  fieldBeside,
  fieldFor,
  fieldsWith,
  inWell,
  placeName,
  refusedName,
  wellAtEnd,
  wellBeside,
  wellName,
  wellToward,
  wellTyped,
  wishOf,
  type Plate,
} from "./plate";

const PLATE: Plate = {
  rows: ["A", "B"],
  columns: ["1", "2", "3"],
  wells: ["A/1", "A/3", "B/2"],
  fields: [{ path: "A/3/0" }, { path: "A/3/1" }],
};
const TWICE: Plate = {
  ...PLATE,
  acquisitions: [{ id: "1601", name: "Before" }, { id: "1602" }],
  fields: [
    { path: "A/3/0", acquisition: "1601" },
    { path: "A/3/1", acquisition: "1601" },
    { path: "A/3/2", acquisition: "1602" },
    { path: "A/3/3", acquisition: "1602" },
  ],
};
const NONE = new Set<string>();

describe("a well", () => {
  it("is called as people call it, unless its row and its column could not be told apart", () => {
    const names = ["A/3", "AA/01", "1/2", "A/1b", "drug/1", "low dose/1"].map(wellName);
    expect(names).toEqual(["A3", "AA01", "1/2", "A/1b", "drug1", "low dose/1"]);
  });

  it("is found by its name, however that is typed", () => {
    const padded: Plate = { ...PLATE, wells: ["B/03", "AA/10", "1/2", "low dose/1"] };
    const found = (...typed: string[]) => typed.map((name) => wellTyped(padded, name));
    expect(new Set(found("b3", " B 3 ", "B03", "b/3", "B/03"))).toEqual(new Set(["B/03"]));
    const wells = ["AA/10", "1/2", "1/2", "low dose/1"];
    expect(found("aa10", "1/2", "1 2", "Low dose 1")).toEqual(wells);
    expect(new Set(found("B4", "", "3", "B30", "12", "A10"))).toEqual(new Set([undefined]));
  });
});

describe("the name of a picture", () => {
  it("says what tells it from the others of its plate", () => {
    expect(placeName({ ...PLATE, fields: [{ path: "A/3/0" }] }, "A/3/0")).toBe("A3");
    expect(placeName(PLATE, "A/3/1")).toBe("A3, field 2");
    expect(placeName(TWICE, "A/3/1")).toBe("A3, Before, field 2");
    expect(placeName(TWICE, "A/3/2")).toBe("A3, Acquisition 2, field 1");
    const names = acquisitionsIn({ ...TWICE, acquisitions: [] }).map(({ name }) => name);
    expect(names).toEqual(["Acquisition 1601", "Acquisition 1602"]);
  });

  it("is only that of the well if another one is open", () => {
    expect(refusedName(PLATE, "B/2/1")).toBe("Well B2");
    expect(refusedName(PLATE, "A/3/1")).toBe("A3, field 2");
  });
});

describe("the next picture", () => {
  it("is the same field of the next well that holds something, row by row", () => {
    expect(wellBeside(PLATE, "A/1/1", 1, NONE)).toBe("A/3/1");
    expect(wellBeside(PLATE, "A/3/1", 1, NONE)).toBe("B/2/1");
    expect(wellBeside(PLATE, "A/3/1", -1, NONE)).toBe("A/1/1");
    expect(inWell("B/2", "A/3/1")).toBe("B/2/1");
  });

  it("is not there after the last one and before the first", () => {
    expect(wellBeside(PLATE, "B/2/0", 1, NONE)).toBeNull();
    expect(wellBeside(PLATE, "A/1/0", -1, NONE)).toBeNull();
    expect(beside(["0", "1"], "1", 1, NONE)).toBeNull();
  });

  it("is not one that could not be opened", () => {
    const lost = new Set(["A/3/1", "A/1/0"]);
    expect(wellBeside(PLATE, "A/1/1", 1, lost)).toBe("B/2/1");
    expect(wellBeside(PLATE, "A/1/0", 1, lost)).toBe("A/3/0");
    expect(wellBeside(PLATE, "A/3/0", -1, lost)).toBeNull();
  });

  it("may be another field of the same acquisition", () => {
    expect(fieldBeside(PLATE, "A/3/0", "A/3/0", 1, NONE)).toBe("A/3/1");
    expect(fieldBeside(TWICE, "A/3/1", "A/3/1", 1, NONE)).toBeNull();
    expect(fieldBeside(TWICE, "A/3/3", "A/3/3", -1, NONE)).toBe("A/3/2");
    expect(fieldsWith(TWICE, "A/3/3").map(({ path }) => path)).toEqual(["A/3/2", "A/3/3"]);
    // The next well is on its way, and nobody knows its fields yet.
    expect(fieldBeside(PLATE, "A/3/0", "B/2/0", 1, NONE)).toBe("B/2/1");
  });

  it("lies in the direction of an arrow, with holes and up to the edge", () => {
    expect(wellToward(PLATE, "A/1", [0, 1])).toBe("A/3");
    expect(wellToward(PLATE, "A/3", [0, 1])).toBeNull();
    expect(wellToward(PLATE, "A/3", [1, 0])).toBeNull();
    expect(wellAtEnd(PLATE, "A/3", "first")).toBe("A/1");
    expect(wellAtEnd(PLATE, "A/1", "last")).toBe("A/3");
  });
});

describe("the field that somebody wants to see in every well", () => {
  it("has a place in its acquisition, whatever it is called", () => {
    const wish = wishOf(TWICE, "A/3/2");
    expect(wish).toEqual({ acquisition: "1602", number: 0 });
    // This well has one field less, and its writer has counted on.
    const fields = [
      { path: "B/2/0", acquisition: "1601" },
      { path: "B/2/1", acquisition: "1602" },
      { path: "B/2/2", acquisition: "1602" },
    ];
    expect(fieldFor({ ...TWICE, fields }, wish)).toBe("B/2/1");
  });

  it("is the first of its acquisition if there are not so many, else that of the well", () => {
    const fields = [{ path: "B/2/0", acquisition: "1601" }];
    expect(fieldFor({ ...TWICE, fields }, { acquisition: "1601", number: 1 })).toBe("B/2/0");
    expect(fieldFor({ ...TWICE, fields }, { acquisition: "1602", number: 0 })).toBe("B/2/0");
  });
});
