import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { Hdf5ViewerTreeNode } from "@/types";

import { Hdf5Navigator } from "./Hdf5Navigator";

const dataset = (name: string, shape: number[]): Hdf5ViewerTreeNode =>
  ({
    node_type: "dataset",
    name,
    path: `/Cells/${name}`,
    shape,
    dtype: "float32",
    children: [],
  }) as unknown as Hdf5ViewerTreeNode;

const tree = [
  {
    node_type: "group",
    name: "Cells",
    path: "/Cells",
    children: [dataset("Diameters", [12]), dataset("FeatureIds", [4, 4, 4]), dataset("Phases", [4, 4, 4])],
  },
] as unknown as Hdf5ViewerTreeNode[];

const renderNavigator = (onSelect = vi.fn()) => {
  render(<Hdf5Navigator tree={tree} selectedPath="/Cells/FeatureIds" onSelect={onSelect} truncated={false} />);
  return { onSelect, search: screen.getByRole("combobox", { name: "Find datasets" }) };
};

const row = (name: RegExp) => screen.getByRole("option", { name });

describe("Hdf5Navigator", () => {
  it("names the list, counts it and marks the open dataset", () => {
    renderNavigator();

    const side = screen.getByRole("complementary", { name: "Dataset browser" });
    expect(within(side).getByText("3 datasets")).toBeInTheDocument();
    expect(row(/^FeatureIds/)).toHaveAttribute("aria-current", "true");
    expect(row(/^Diameters/)).not.toHaveAttribute("aria-current");
  });

  it("walks the list with the arrow keys and opens the active row with Enter", () => {
    const { onSelect, search } = renderNavigator();

    fireEvent.keyDown(search, { key: "ArrowDown" });
    expect(onSelect).not.toHaveBeenCalled();
    fireEvent.keyDown(search, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("/Cells/Phases");
  });

  it("filters by name, says how many match, and clears", () => {
    const { search } = renderNavigator();

    fireEvent.change(search, { target: { value: "diam" } });
    expect(screen.getByText("1 matching dataset")).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /^Phases/ })).not.toBeInTheDocument();

    fireEvent.change(search, { target: { value: "nothing like it" } });
    expect(
      screen.getByText("No dataset matches. Clear the search or try a broader word.")
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    expect(search).toHaveValue("");
    expect(screen.getByText("3 datasets")).toBeInTheDocument();
  });
});
