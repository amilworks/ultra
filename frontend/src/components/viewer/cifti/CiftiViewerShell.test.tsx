import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ApiClient } from "@/lib/api";
import type { CiftiCarpetResponse, CiftiConnectivityResponse, UploadViewerInfo } from "@/types";

import { CiftiViewerShell } from "./CiftiViewerShell";

const base64 = (bytes: Uint8Array): string => btoa(String.fromCharCode(...bytes));

const carpet: CiftiCarpetResponse = {
  rows: 4,
  cols: 6,
  clip_z: 3,
  source_rows: 91_282,
  structures: [{ name: "CIFTI_STRUCTURE_CORTEX_LEFT", start: 0, end: 4 }],
  column_axis: { role: "series", size: 6, step: 0.72, unit: "s" },
  data: base64(new Uint8Array(24)),
};

const connectivity: CiftiConnectivityResponse = {
  n: 2,
  min: -0.7,
  max: 1,
  dtype: "float32",
  computed: true,
  data: base64(new Uint8Array(new Float32Array([1, -0.7, -0.7, 1]).buffer)),
};

const viewerInfo = {
  kind: "cifti",
  file_id: "file-cifti",
  original_name: "rest.dtseries.nii",
  cifti: {
    cifti_type: "dense timeseries",
    views: ["carpet", "connectivity"],
    rows: 91_282,
    cols: 6,
    service_urls: { download: "/v2/resources/file-cifti/download" },
  },
} as unknown as UploadViewerInfo;

const factValue = (label: string) => screen.getByText(label, { selector: "dt" }).nextElementSibling;

describe("CiftiViewerShell", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        disconnect() {}
      }
    );
    Object.defineProperty(document, "fonts", {
      configurable: true,
      value: { load: vi.fn(async () => []) },
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    Reflect.deleteProperty(document, "fonts");
  });

  it("offers both views as tabs, with the facts of the matrix and its units", async () => {
    const getCiftiCarpet = vi.fn(async () => carpet);
    const getCiftiConnectivity = vi.fn(async () => connectivity);
    render(
      <CiftiViewerShell
        viewerInfo={viewerInfo}
        apiClient={{ getCiftiCarpet, getCiftiConnectivity } as unknown as ApiClient}
      />
    );

    const tabs = screen.getByRole("tablist", { name: "CIFTI view" });
    expect(within(tabs).getByRole("tab", { name: "Carpet plot" })).toHaveAttribute("aria-selected", "true");
    // The file's name belongs to the screen header.
    expect(screen.queryByText("rest.dtseries.nii")).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Download original" })).toHaveAttribute(
      "href",
      "/v2/resources/file-cifti/download"
    );

    await screen.findByRole("radio", { name: "Diverging" });
    expect(factValue("Matrix")).toHaveTextContent("4 × 6");
    expect(factValue("Grayordinates")).toHaveTextContent("91,282 (sampled to 4)");
    expect(factValue("TR")).toHaveTextContent("0.72s");
    expect(factValue("View")).toHaveTextContent("all frames");
    expect(getCiftiConnectivity).not.toHaveBeenCalled();

    fireEvent.mouseDown(within(tabs).getByRole("tab", { name: "Connectivity" }), { button: 0 });
    await waitFor(() => expect(factValue("Matrix")).toHaveTextContent("2 × 2 nodes"));
    expect(factValue("Values")).toHaveTextContent("Correlation (computed from timeseries)");
    expect(factValue("Range")).toHaveTextContent("-0.70 … 1.00");

    // Each matrix is read once, however often its tab is opened.
    fireEvent.mouseDown(within(tabs).getByRole("tab", { name: "Carpet plot" }), { button: 0 });
    await screen.findByRole("radio", { name: "Diverging" });
    expect(getCiftiCarpet).toHaveBeenCalledTimes(1);
  });

  it("says what failed, keeps the raw message under Details, and tries again", async () => {
    const getCiftiCarpet = vi
      .fn<() => Promise<CiftiCarpetResponse>>()
      .mockRejectedValueOnce(new Error("cifti reader: 503"))
      .mockResolvedValue(carpet);
    render(<CiftiViewerShell viewerInfo={viewerInfo} apiClient={{ getCiftiCarpet } as unknown as ApiClient} />);

    const problem = await screen.findByRole("alert");
    expect(problem).toHaveTextContent("The carpet plot couldn't be loaded");
    expect(screen.queryByText("cifti reader: 503")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    expect(screen.getByText("cifti reader: 503")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await screen.findByRole("radio", { name: "Diverging" });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
