import { expect, it } from "vitest";
import { formatViewerSurfaceLabel } from "./shared";

it("the views have the names that they have in Lens, which fit side by side on a phone", () => {
  const names = ["2d", "mpr", "volume", "metadata"].map(formatViewerSurfaceLabel);
  expect(names).toEqual(["2D", "Slices", "Volume", "Metadata"]);
});
