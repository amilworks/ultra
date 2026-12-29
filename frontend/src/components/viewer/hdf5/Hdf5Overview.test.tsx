import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ApiClient } from "@/lib/api";
import type { Hdf5DatasetSummary, UploadViewerInfo } from "@/types";

import { Hdf5Contents, Hdf5ViewerShell } from "./Hdf5Overview";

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
  MaterialsHdf5Dashboard: ({ section }: { section: string }) => (
    <div data-testid="materials-dashboard">{section}</div>
  ),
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

describe("the sections of a file from materials science", () => {
  const chart = { title: "Volumes", data: [] };
  const ofAll = { grain_charts: [chart], orientation_charts: [chart], synthetic_stats: [chart] };
  const show = (
    capabilities: string[],
    showsMaps: boolean,
    { view = "materials", charts = {} as Partial<Record<keyof typeof ofAll, []>> } = {}
  ) => {
    const hdf5 = viewerInfo.hdf5!;
    const materials = { ...hdf5.materials!, capabilities, recommended_view: view as "materials" };
    const getHdf5MaterialsDashboard = vi.fn(async () => ({ ...ofAll, ...charts }));
    render(
      <Hdf5Contents
        fileId="file-hdf5"
        hdf5={{ ...hdf5, materials }}
        apiClient={{ getHdf5MaterialsDashboard } as unknown as ApiClient}
        selectedDatasetPath={datasetPath}
        onSelectedDatasetPathChange={vi.fn()}
        selectedDatasetSummary={datasetSummary}
        cacheDatasetSummary={vi.fn()}
        showsMaps={showsMaps}
      />
    );
    return { getHdf5MaterialsDashboard };
  };
  const sections = () => screen.queryAllByRole("tab").map((tab) => tab.textContent);

  it("are its maps, a chart section for each kind of numbers in it, and all datasets", async () => {
    show(["maps", "orientation", "synthetic_stats"], true);
    expect(sections()).toEqual(["Maps", "Orientation", "Synthetic stats", "Explorer"]);
    expect(await screen.findByTestId("materials-dashboard")).toHaveTextContent("maps");
  });

  it("begin with the charts where the maps are shown as pictures", async () => {
    show(["maps", "grain_metrics"], false);
    expect(sections()).toEqual(["Grains", "Explorer"]);
    expect(await screen.findByTestId("materials-dashboard")).toHaveTextContent("grains");
  });

  it("are not there if nothing but the datasets is left to show", () => {
    const { getHdf5MaterialsDashboard } = show(["maps"], false);
    expect(sections()).toEqual([]);
    expect(screen.getByTestId("hdf5-inspector")).toBeInTheDocument();
    expect(getHdf5MaterialsDashboard).not.toHaveBeenCalled();
  });

  it("begin with the datasets if the server recommends that", () => {
    const { getHdf5MaterialsDashboard } = show(["grain_metrics"], true, { view: "explorer" });
    expect(screen.getByRole("tab", { name: "Explorer" })).toHaveAttribute("aria-selected", "true");
    expect(getHdf5MaterialsDashboard).not.toHaveBeenCalled();
  });

  // Of a scan with orientations, but without grains, there is nothing to draw but its maps.
  it("go when there turns out to be no chart, and the next one opens", async () => {
    show(["orientation", "grain_metrics"], false, { charts: { grain_charts: [] } });
    expect(sections()).toEqual(["Grains", "Orientation", "Explorer"]);
    expect(await screen.findByTestId("materials-dashboard")).toHaveTextContent("orientation");
    expect(sections()).toEqual(["Orientation", "Explorer"]);
  });

  it("leave the datasets alone if none of them has a chart", async () => {
    const { getHdf5MaterialsDashboard } = show(["orientation"], false, {
      charts: { orientation_charts: [] },
    });
    expect(sections()).toEqual(["Orientation", "Explorer"]);
    await waitFor(() => expect(sections()).toEqual([]));
    expect(screen.getByTestId("hdf5-inspector")).toBeInTheDocument();
    expect(getHdf5MaterialsDashboard).toHaveBeenCalledTimes(1);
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
