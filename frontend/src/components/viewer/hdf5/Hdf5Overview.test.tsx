import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ApiClient } from "@/lib/api";
import type { Hdf5DatasetSummary, UploadViewerInfo } from "@/types";

import { Hdf5ViewerShell } from "./Hdf5Overview";

vi.mock("./Hdf5Navigator", () => ({
  Hdf5Navigator: () => <div data-testid="hdf5-navigator" />,
}));

vi.mock("./Hdf5Inspector", () => ({
  Hdf5Inspector: ({ error, onRetry }: { error: string | null; onRetry: () => void }) => (
    <div data-testid="hdf5-inspector">
      {error ? <button onClick={onRetry}>{error}</button> : null}
    </div>
  ),
}));

vi.mock("./MaterialsHdf5Dashboard", () => ({
  MaterialsHdf5Dashboard: () => <div data-testid="materials-dashboard" />,
}));

vi.mock("./PhaseMetadataSummary", () => ({
  PhaseMetadataSummary: () => null,
}));

const datasetPath = "/Data/FeatureIds";
const datasetSummary = {
  file_id: "file-hdf5",
  dataset_path: datasetPath,
  dataset_name: "FeatureIds",
  preview_kind: "label_volume",
} as Hdf5DatasetSummary;

const viewerInfo = {
  kind: "hdf5",
  file_id: "file-hdf5",
  original_name: "microstructure.dream3d",
  hdf5: {
    enabled: true,
    supported: true,
    error: null,
    default_dataset_path: datasetPath,
    tree: [
      {
        node_type: "dataset",
        name: "FeatureIds",
        path: datasetPath,
        children: [],
      },
    ],
    summary: {
      group_count: 1,
      dataset_count: 1,
      truncated: false,
      dataset_kinds: { label_volume: 1 },
      geometry: { dimensions: [96, 64, 12] },
    },
    root_attributes: {},
    limitations: [],
    materials: {
      detected: true,
      schema: "dream3d",
      capabilities: [],
      phase_names: [],
      feature_id_scan_complete: true,
      recommended_view: "explorer",
    },
  },
} as unknown as UploadViewerInfo;

describe("Hdf5ViewerShell datasets", () => {
  it("reads a dataset again when it could not be read", async () => {
    const getHdf5DatasetSummary = vi
      .fn()
      .mockRejectedValueOnce(new Error("chunk 14 is unreadable"))
      .mockResolvedValueOnce(datasetSummary);
    const cacheDatasetSummary = vi.fn();
    render(
      <Hdf5ViewerShell
        viewerInfo={viewerInfo}
        apiClient={{ getHdf5MaterialsDashboard: vi.fn(), getHdf5DatasetSummary } as unknown as ApiClient}
        selectedDatasetPath={datasetPath}
        onSelectedDatasetPathChange={vi.fn()}
        selectedDatasetSummary={null}
        cacheDatasetSummary={cacheDatasetSummary}
      />
    );
    fireEvent.click(await screen.findByRole("button", { name: "chunk 14 is unreadable" }));
    await waitFor(() => expect(cacheDatasetSummary).toHaveBeenCalledWith(datasetSummary));
    expect(getHdf5DatasetSummary.mock.calls).toEqual([
      ["file-hdf5", datasetPath],
      ["file-hdf5", datasetPath],
    ]);
  });
});

describe("Hdf5ViewerShell fullscreen", () => {
  it("owns native fullscreen focus and restores the trigger after native exit", () => {
    let fullscreenElement: Element | null = null;
    const fullscreenElementDescriptor = Object.getOwnPropertyDescriptor(
      document,
      "fullscreenElement"
    );
    Object.defineProperty(document, "fullscreenElement", {
      configurable: true,
      get: () => fullscreenElement,
    });

    try {
      const apiClient = { getHdf5MaterialsDashboard: vi.fn() } as unknown as ApiClient;
      const { container } = render(
        <Hdf5ViewerShell
          viewerInfo={viewerInfo}
          apiClient={apiClient}
          selectedDatasetPath={datasetPath}
          onSelectedDatasetPathChange={vi.fn()}
          selectedDatasetSummary={datasetSummary}
          cacheDatasetSummary={vi.fn()}
        />
      );
      const root = container.querySelector<HTMLElement>("[data-hdf5-workspace-root='true']")!;
      const trigger = screen.getByRole("button", { name: "Full screen" });
      Object.defineProperty(root, "requestFullscreen", {
        configurable: true,
        value: vi.fn(async () => undefined),
      });

      trigger.focus();
      fireEvent.click(trigger);
      fullscreenElement = root;
      fireEvent(document, new Event("fullscreenchange"));
      expect(root).toHaveAttribute("data-hdf5-fullscreen", "true");
      expect(root).toHaveFocus();

      fullscreenElement = null;
      fireEvent(document, new Event("fullscreenchange"));
      expect(root).toHaveAttribute("data-hdf5-fullscreen", "false");
      expect(trigger).toHaveFocus();
    } finally {
      if (fullscreenElementDescriptor) {
        Object.defineProperty(document, "fullscreenElement", fullscreenElementDescriptor);
      } else {
        Reflect.deleteProperty(document, "fullscreenElement");
      }
    }
  });

  it("uses CSS fullscreen when the native API is unavailable and exits on Escape", () => {
    const getHdf5MaterialsDashboard = vi.fn();
    const apiClient = { getHdf5MaterialsDashboard } as unknown as ApiClient;
    const { container } = render(
      <Hdf5ViewerShell
        viewerInfo={viewerInfo}
        fileContext="HDF5 · 6.4 GB"
        apiClient={apiClient}
        selectedDatasetPath={datasetPath}
        onSelectedDatasetPathChange={vi.fn()}
        selectedDatasetSummary={datasetSummary}
        cacheDatasetSummary={vi.fn()}
      />
    );

    const root = container.querySelector<HTMLElement>("[data-hdf5-workspace-root='true']");
    expect(root).toHaveAttribute("data-hdf5-fullscreen", "false");
    expect(getHdf5MaterialsDashboard).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Full screen" }));
    expect(root).toHaveAttribute("data-hdf5-fullscreen", "true");
    expect(screen.getByRole("button", { name: "Exit full screen" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Full screen" })).not.toBeInTheDocument();
    // Full screen covers the page's header, so it says the name and the size itself.
    expect(root?.querySelector(".viewer-fullscreen-name")).toHaveTextContent("microstructure.dream3dHDF5 · 6.4 GB");

    // What is open over the file closes first, and the file stays as it is.
    fireEvent.click(screen.getByRole("button", { name: "About this file" }));
    fireEvent.keyDown(screen.getByRole("dialog", { name: "About this file" }), { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "About this file" })).not.toBeInTheDocument();
    expect(root).toHaveAttribute("data-hdf5-fullscreen", "true");

    fireEvent.keyDown(window, { key: "Escape" });
    expect(root).toHaveAttribute("data-hdf5-fullscreen", "false");
  });
});
