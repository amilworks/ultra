import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { NOTHING_FOUND } from "../../model/contrast";
import { setThreshold } from "../../model/mask";
import type { Plate } from "../../model/plate";
import { setWindow } from "../../model/state";
import type { FileLike } from "../../testing";
import { choose, click, enter, field, marked, namesOf, openPanel, press } from "./testing";

const PLATE: Plate = {
  rows: ["A", "B"],
  columns: ["1", "2", "3"],
  wells: ["A/1", "A/3", "B/2", "B/3"],
  fields: [{ path: "A/3/0" }, { path: "A/3/1" }],
};
const TWICE: Plate = {
  ...PLATE,
  acquisitions: [{ id: "1601", name: "Before" }, { id: "1602" }],
  fields: ["1601", "1601", "1602"].map((acquisition, name) => {
    return { path: `A/3/${name}`, acquisition };
  }),
};
const FIELD: FileLike = { size: [512, 512, 1], channels: [{ name: "DAPI" }], plate: PLATE };

/** The panel of a field, and what is asked for in it. */
const openField = (plate: Plate = PLATE, picture = "A/3/0") => {
  const panel = openPanel({ ...FIELD, plate }, undefined, { picture });
  const { controller } = panel;
  const asked: string[] = [];
  vi.spyOn(controller, "openPicture").mockImplementation((path) => {
    asked.push(path);
    act(() => controller.asked.set(path));
  });
  return { ...panel, asked };
};
const cell = (name: string) => screen.getByRole("gridcell", { name });
const onMap = (key: string, more: object = {}) =>
  fireEvent.keyDown(document.activeElement ?? document.body, { key, ...more });

describe("the wells of a plate", () => {
  it("come before everything else, and take the place of the list of pictures", () => {
    openField();
    expect(namesOf("heading")[0]).toBe("Well");
    expect(screen.queryByRole("combobox", { name: "Picture" })).toBeNull();
    expect(field("Well")).toHaveValue("A3");
    // A phone has to offer letters for it.
    expect(field("Well")).not.toHaveAttribute("inputmode");
  });

  it("lie as on the plate, with the open one marked and the empty ones out of reach", () => {
    openField();
    const rows = within(screen.getByRole("grid", { name: "Wells" })).getAllByRole("row");
    expect(rows).toHaveLength(3);
    expect(namesOf("columnheader")).toEqual(["1", "2", "3"]);
    const cells = ["A1", "A2, no picture", "A3", "B1, no picture", "B2", "B3"];
    expect(namesOf("gridcell")).toEqual(cells);
    expect(cell("A3")).toHaveAttribute("aria-selected", "true");
    expect(cell("A3")).toHaveAttribute("tabindex", "0");
    expect(screen.getAllByRole("gridcell", { selected: true })).toHaveLength(1);
    expect(cell("B1, no picture")).toHaveAttribute("aria-disabled", "true");
  });

  it("open with a press, and those without a picture do nothing", () => {
    const { asked } = openField();
    fireEvent.click(cell("B2"));
    fireEvent.click(cell("A2, no picture"));
    fireEvent.click(cell("B2"));
    expect(asked).toEqual(["B/2/0"]);
    expect(cell("B2")).toHaveAttribute("aria-selected", "true");
  });

  it("open with the arrow keys, over the holes, and the focus goes along", () => {
    const { asked } = openField();
    act(() => cell("A3").focus());
    // To the left there is nothing after A1, and nothing below it.
    const keys = ["ArrowLeft", "ArrowLeft", "ArrowDown", "End", "ArrowDown", "Home"];
    for (const key of keys) onMap(key);
    expect(asked).toEqual(["A/1/0", "A/3/0", "B/3/0", "B/2/0"]);
    expect(cell("B2")).toHaveFocus();
  });

  it("wait for the picture while a key is held", () => {
    const { asked, controller } = openField();
    const isThere = vi.spyOn(controller, "isThere", "get").mockReturnValue(false);
    act(() => cell("A3").focus());
    onMap("ArrowDown", { repeat: true });
    expect(asked).toEqual([]);
    isThere.mockReturnValue(true);
    onMap("ArrowDown", { repeat: true });
    expect(asked).toEqual(["B/3/0"]);
  });

  it("are found by a name that is typed, and an unknown one goes away again", () => {
    const { asked } = openField();
    enter("Well", "b02");
    expect(asked).toEqual(["B/2/0"]);
    expect(field("Well")).toHaveValue("B2");
    enter("Well", "H12");
    expect(asked).toHaveLength(1);
    expect(field("Well")).toHaveValue("B2");
  });

  it("come one after the other, without those that could not be opened", () => {
    const { asked, controller } = openField();
    controller.lost.add("B/2/0");
    act(() => controller.asked.set("A/3/0"));
    click("button", "Well, next");
    expect(asked).toEqual(["B/3/0"]);
    const next = screen.getByRole("button", { name: "Well, next" });
    expect(next).toHaveAttribute("aria-disabled", "true");
    click("button", "Well, previous");
    expect(asked).toEqual(["B/3/0", "A/3/0"]);
  });

  it("say what a pointer is on", () => {
    openField();
    fireEvent.pointerOver(cell("B1, no picture"));
    expect(screen.getByText("B1, no picture")).toBeInTheDocument();
    fireEvent.pointerOver(cell("B2"));
    expect(screen.getByText("B2")).toBeInTheDocument();
    // The open one stands in the field.
    fireEvent.pointerOver(cell("A3"));
    expect(screen.queryByText("A3")).toBeNull();
  });

  it.each([
    ["98 columns", 1, 98, true],
    ["99 columns", 1, 99, false],
    ["99 rows", 99, 1, false],
  ])("have a map if they can be told apart there: %s", (_, rowCount, columnCount, hasMap) => {
    const names = (count: number) => Array.from({ length: count }, (_, at) => String(at));
    const [rows, columns] = [names(rowCount), names(columnCount)];
    const wells = rows.flatMap((row) => columns.map((column) => `${row}/${column}`));
    const plate = { rows, columns, wells, fields: [{ path: "0/0/0" }] };
    const { asked } = openField(plate, "0/0/0");
    expect(screen.queryAllByRole("grid", { name: "Wells" })).toHaveLength(hasMap ? 1 : 0);
    // The buttons and the name lead on in any case.
    click("button", "Well, next");
    enter("Well", wells[50]);
    expect(asked).toEqual([wells[1], wells[50]].map((well) => `${well}/0`));
  });
});

describe("the fields of a well", () => {
  it("have a slider, but only if there are several", () => {
    const { asked, unmount } = openField();
    press("Field", "ArrowRight");
    expect(asked).toEqual(["A/3/1"]);
    unmount();
    openField({ ...PLATE, fields: PLATE.fields.slice(0, 1) });
    expect(screen.queryByRole("slider", { name: "Field" })).toBeNull();
    expect(screen.queryByRole("combobox", { name: "Acquisition" })).toBeNull();
  });

  it("are those of one acquisition, and the other one opens at the same field", () => {
    const { asked } = openField(TWICE);
    expect(screen.getByRole("combobox", { name: "Acquisition" })).toHaveTextContent("Before");
    choose("Acquisition", "Acquisition 2");
    expect(asked).toEqual(["A/3/2"]);
    expect(screen.queryByRole("slider", { name: "Field" })).toBeNull();
  });

  it("are chosen for the well that is still on its way", () => {
    const { asked } = openField(TWICE);
    click("button", "Well, next");
    press("Field", "ArrowRight");
    press("Field", "ArrowRight");
    expect(asked).toEqual(["B/2/0", "B/2/1"]);
    press("Field", "ArrowLeft");
    choose("Acquisition", "Acquisition 2");
    expect(asked.slice(2)).toEqual(["B/2/0", "B/2/2"]);
    const acquisition = screen.getByRole("combobox", { name: "Acquisition" });
    expect(acquisition).toHaveTextContent("Acquisition 2");
  });
});

describe("the contrast of all wells", () => {
  const found = { ...NOTHING_FOUND, auto: { low: 5, high: 9 }, seen: { low: 0, high: 9 } };

  it("is marked until somebody chooses another one, even if that is the same", () => {
    const { session, apply } = openField();
    const wells = { low: 5, high: 9 };
    act(() => session.windows.findings.set([{ ...found, wells }]));
    act(() => session.windows.followWells(0));
    expect(marked("Window")).toEqual(["All wells"]);
    click("radio", "Auto");
    expect(marked("Window")).toEqual(["Auto"]);
    apply(setWindow(0, { low: 1, high: 2 }));
    expect(marked("Window")).toEqual([]);
    click("radio", "All wells");
    expect(marked("Window")).toEqual(["All wells"]);
    expect(session.state.get().channels[0]).toMatchObject({ window: wells, isChosen: false });
    apply(setThreshold(0, 7));
    expect(marked("Window")).toEqual(["Mask"]);
    click("radio", "All wells");
    expect(marked("Window")).toEqual(["All wells"]);
  });

  it("is not on offer before a well has shown anything", () => {
    openField();
    expect(namesOf("radio")).not.toContain("All wells");
  });
});
