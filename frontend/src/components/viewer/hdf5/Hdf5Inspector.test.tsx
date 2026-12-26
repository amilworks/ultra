import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ApiClient } from "@/lib/api";
import type { Hdf5DatasetSummary, UploadViewerInfo } from "@/types";

import { Hdf5Inspector } from "./Hdf5Inspector";

describe("Hdf5Inspector", () => {
  it("offers a dataset that could not be read once more", () => {
    const onRetry = vi.fn();
    render(
      <Hdf5Inspector
        apiClient={{} as ApiClient}
        summary={null}
        activeDatasetPath="/Data/FeatureIds"
        hdf5={{} as NonNullable<UploadViewerInfo["hdf5"]>}
        loading={false}
        error="chunk 14 is unreadable"
        onRetry={onRetry}
      />
    );
    expect(screen.getByRole("alert")).toHaveTextContent("This dataset couldn’t be read");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("names the phases beside what else is known about the file", () => {
    const summary = {
      dataset_path: "/Data/Weights",
      dataset_name: "Weights",
      shape: [2],
      slice_axes: [],
      capabilities: [],
    } as unknown as Hdf5DatasetSummary;
    const hdf5 = {
      summary: { group_count: 3, dataset_count: 12 },
      root_attributes: {},
      limitations: [],
      materials: { phase_names: ["Nickel", "Titanium"], phase_names_source: "stored_metadata" },
    } as unknown as NonNullable<UploadViewerInfo["hdf5"]>;
    render(
      <Hdf5Inspector
        apiClient={{} as ApiClient}
        summary={summary}
        activeDatasetPath={summary.dataset_path}
        hdf5={hdf5}
        loading={false}
        error={null}
        onRetry={vi.fn()}
      />
    );
    fireEvent.mouseDown(screen.getByRole("tab", { name: "File" }), { button: 0, ctrlKey: false });
    expect(screen.getByText("Stored phase metadata").nextSibling).toHaveTextContent("Nickel · Titanium");
  });
});
