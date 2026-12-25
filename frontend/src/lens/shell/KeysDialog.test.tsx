import { fireEvent, screen, within } from "@testing-library/react";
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

const show = (like: FileLike) => {
  const onOpenChange = vi.fn();
  renderInLens(<KeysDialog open onOpenChange={onOpenChange} />, sessionFor(like).session);
  const list = screen.getByRole("dialog", { name: "Keys" });
  const keys = within(list).getAllByRole("term");
  return { onOpenChange, keys: keys.map(({ textContent }) => textContent) };
};

const ALWAYS = ["Shift + arrows", "+ −", "0", "Enter", "M", "F", "Esc", "?"];
const DEPTH = ["Page Up, Page Down", "Home, End", "Arrows"];

it.each([
  ["a photograph", PHOTO, []],
  ["one with more than 8 bits", DEEP_PHOTO, ["Hold C and drag"]],
  ["colour pictures of slices", COLOR_STACK, ["↑ ↓ ← →", ...DEPTH, "Hold C and drag"]],
  ["a thin section", STAINS, ["1 to 9", "Hold C and drag"]],
  ["a scan", SCAN, ["↑ ↓ ← →", ...DEPTH, "Hold C and drag"]],
  ["labels", ORGANS, ["↑ ↓ ← →", ...DEPTH]],
  ["cells over time", CELLS, ["↑ ↓", "← →", ...DEPTH, "1 to 9", "Hold C and drag"]],
])("lists only the keys that do something in this file: %s", (_what, like, more) => {
  expect(show(like).keys.sort()).toEqual([...ALWAYS, ...more].sort());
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
