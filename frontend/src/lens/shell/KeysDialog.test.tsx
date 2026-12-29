import { cleanup, fireEvent, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import {
  CELLS,
  COLOR_STACK,
  DEEP_PHOTO,
  ORGANS,
  PHOTO,
  renderInLens,
  SCAN,
  sessionFor,
  STAINS,
  type FileLike,
} from "../testing";
import { KeysDialog } from "./KeysDialog";

const show = (like: FileLike, picture?: string) => {
  const onOpenChange = vi.fn();
  const { session } = sessionFor(like);
  renderInLens(<KeysDialog open onOpenChange={onOpenChange} />, session, { picture });
  const list = screen.getByRole("dialog", { name: "Keys" });
  const keys = within(list).getAllByRole("term");
  return { onOpenChange, keys: keys.map(({ textContent }) => textContent) };
};

const ALWAYS = ["Shift + arrows", "+ −", "0", "Enter", "M", "F", "Esc", "?"];
const DEPTH = ["Page Up, Page Down", "Home, End", "Arrows"];

it.each([
  ["a photograph", PHOTO, []],
  ["one with more than 8 bits", DEEP_PHOTO, ["Hold C and drag"]],
  ["colour pictures of slices", COLOR_STACK, ["↑ ↓ ← →", "Space", ...DEPTH, "Hold C and drag"]],
  ["a thin section", STAINS, ["1 to 9", "Hold C and drag"]],
  ["a scan", SCAN, ["↑ ↓ ← →", "Space", ...DEPTH, "Hold C and drag"]],
  ["labels", ORGANS, ["↑ ↓ ← →", "Space", ...DEPTH]],
  ["cells over time", CELLS, ["↑ ↓", "← →", "Space", ...DEPTH, "1 to 9", "Hold C and drag"]],
])("lists only the keys that do something in this file: %s", (_what, like, more) => {
  expect(show(like).keys.sort()).toEqual([...ALWAYS, ...more].sort());
});

it("lists those that open the next picture where there is one", () => {
  const says = (like: Partial<FileLike>, picture: string) => {
    const { keys } = show({ ...PHOTO, ...like }, picture);
    const values = screen.getAllByRole("definition").map(({ textContent }) => textContent);
    cleanup();
    return keys.flatMap((key, at) => (key?.endsWith("N, P") ? [`${key}: ${values[at]}`] : []));
  };
  const plate = { rows: ["A"], columns: ["1"], wells: ["A/1"], fields: [{ path: "A/1/0" }] };
  const fields = [...plate.fields, { path: "A/1/1" }];
  expect(says({ plate }, "A/1/0")).toEqual(["N, P: Next and previous well"]);
  expect(says({ plate: { ...plate, fields } }, "A/1/0")).toEqual([
    "N, P: Next and previous well",
    "Shift + N, P: Next and previous field",
  ]);
  const images = ["0", "1"].map((path) => ({ path, name: null }));
  expect(says({ images }, "0")).toEqual(["N, P: Next and previous picture"]);
  expect(says({}, "")).toEqual([]);
});

it("says what each of them does", () => {
  show(SCAN);
  const row = screen.getByText("Page Up, Page Down").parentElement;
  expect(within(row as HTMLElement).getByRole("definition")).toHaveTextContent("Ten slices");
});

it("closes", () => {
  const { onOpenChange } = show(SCAN);
  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  expect(onOpenChange).toHaveBeenCalledExactlyOnceWith(false);
});
