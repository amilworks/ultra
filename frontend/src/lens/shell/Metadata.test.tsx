import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  CELLS,
  GUESSED,
  ORGANS,
  PHOTO,
  renderInLens,
  SCAN,
  sessionFor,
  type FileLike,
} from "../testing";
import { Metadata } from "./Metadata";

const show = (like: FileLike, picture?: string) =>
  renderInLens(<Metadata name="a.nii" />, sessionFor(like).session, { picture });

const titles = () => screen.getAllByRole("heading").map(({ textContent }) => textContent);
/** What stands under a title, by what it is called. */
const factsUnder = (title: string): Record<string, string | null> => {
  const group = screen.getByRole("heading", { name: title }).parentElement as HTMLElement;
  const values = within(group).getAllByRole("definition");
  return Object.fromEntries(
    within(group)
      .getAllByRole("term")
      .map(({ textContent }, index) => [textContent, values[index].textContent]),
  );
};

describe("a file says", () => {
  it("its size, its spacing and how it lies in the patient", () => {
    show(SCAN);
    expect(factsUnder("File")).toEqual({
      Name: "a.nii",
      Size: "512 × 512 × 40 vox",
      Spacing: "0.5 × 0.5 × 5 mm",
      Orientation: "x L → R, y P → A, z I → S",
      "Data type": "int16",
    });
  });

  it("no distance between planes that is a guess", () => {
    show(GUESSED);
    expect(factsUnder("File").Spacing).toBe("0.65 × 0.65 × ? µm");
  });

  it("how its axes run, whichever of them they are", () => {
    // Slices from the left to the right, whose lines run down and to the back.
    show({ ...SCAN, indexToWorld: [0, 0, -2, 0, -2, 0, 5, 0, 0, 0, 0, 0] });
    expect(factsUnder("File").Orientation).toBe("x S → I, y A → P, z L → R");
  });

  it("only what it knows: a photograph has neither a spacing nor a time", () => {
    show(PHOTO);
    expect(factsUnder("File")).toEqual({
      Name: "a.nii",
      Size: "1,600 × 900 px",
      "Data type": "uint8, a color picture",
    });
    expect(titles()).toEqual(["File", "Notes"]);
    expect(screen.getByRole("listitem")).toHaveTextContent("No unit of length was found");
  });

  it("that its numbers are the names of things", () => {
    show(ORGANS);
    expect(factsUnder("File")["Data type"]).toBe("uint8, labels");
  });

  it("how far apart its time points are, if it says so", () => {
    const { unmount } = show(CELLS);
    expect(factsUnder("File")).toMatchObject({ "Time points": "12", "Time step": "0.8 s" });
    unmount();
    show({ ...CELLS, timeAxis: null });
    expect(factsUnder("File")).toHaveProperty("Time points");
    expect(factsUnder("File")).not.toHaveProperty("Time step");
  });

  it("nothing about time, if there is only one point of it", () => {
    show({ ...SCAN, times: 1, timeAxis: { step: 1, unit: "millisecond" } });
    expect(Object.keys(factsUnder("File")).join()).not.toContain("Time");
  });
});

describe("of its channels it says", () => {
  it("what they are called, and what the file has set for them", () => {
    show(CELLS);
    expect(factsUnder("Channels")).toEqual({
      DAPI: "100 to 2000",
      GFP: "50 to 900",
      "Channel 3": "0 to 400",
      Cy5: "0 to 65535",
    });
  });

  it("how a stored value becomes a value with a unit", () => {
    const scale = { slope: 2, intercept: -1024 };
    show({ ...SCAN, channels: [{ name: "CT", unit: "HU", scale }] });
    expect(factsUnder("Channels")).toEqual({ CT: "stored value × 2 − 1024 · HU" });
  });

  it("no digits that only come from storing a number with 32 bits or from calculating", () => {
    const scale = { slope: Math.fround(0.37), intercept: 0 };
    const { unmount } = show({ ...SCAN, channels: [{ scale }] });
    expect(factsUnder("Channels")).toEqual({ "Channel 1": "stored value × 0.37" });
    unmount();
    const window = { low: 27315 * 0.01 - 273.15, high: 30 };
    show({ ...SCAN, channels: [{ unit: "C", window, scale: { slope: 0.01, intercept: -273.15 } }] });
    expect(factsUnder("Channels")).toEqual({
      "Channel 1": "0 to 30 · stored value × 0.01 − 273.15 · C",
    });
  });

  it("nothing, if there is one and nothing to say about it", () => {
    const { unmount } = show({ ...SCAN, channels: [{ name: " " }] });
    expect(titles()).toEqual(["File"]);
    unmount();
    show({ ...SCAN, channels: [{ name: "GFP" }] });
    expect(factsUnder("Channels")).toEqual({ GFP: "" });
  });
});

it("lists the levels with their sizes", () => {
  show(CELLS);
  expect(factsUnder("Levels for viewing")).toEqual({
    "Level 0": "1,024 × 1,024 × 96 vox",
    "Level 1": "512 × 512 × 48 vox",
    "Level 2": "256 × 256 × 24 vox",
  });
});

it("lists the pictures of a store, and which one is on the stage", () => {
  const images = [
    { path: "0", name: "Overview" },
    { path: "1", name: null },
  ];
  show({ ...CELLS, images }, "1");
  expect(factsUnder("Pictures")).toEqual({ Overview: "", "1": "On the stage" });
});

it("says of a plate where the picture lies in it, and how many wells have one", () => {
  const plate = {
    name: "Screen 7",
    rows: ["A", "B"],
    columns: ["1", "2", "3"],
    wells: ["A/3", "B/1"],
    fields: [{ path: "A/3/000000" }, { path: "A/3/000001" }],
  };
  show({ ...CELLS, plate }, "A/3/000001");
  expect(factsUnder("Plate")).toEqual({
    Name: "Screen 7",
    "On the stage": "A3, field 2",
    Path: "A/3/000001",
    "Wells with a picture": "2 of 6",
  });
});

it("explains in sentences what was assumed about the file", () => {
  show({ ...SCAN, notes: ["space:pixdim"] });
  expect(titles()).toContain("Notes");
  expect(screen.getByRole("listitem")).toHaveTextContent("Which side is left is not known.");
});

it("can be read by keyboard, however long it is", () => {
  show(SCAN);
  expect(screen.getByRole("group", { name: "Metadata" })).toHaveAttribute("tabindex", "0");
});
