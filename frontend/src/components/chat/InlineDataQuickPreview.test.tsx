import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ApiClient } from "@/lib/api";
import type { UploadedFileRecord } from "@/types";

import { InlineDataQuickPreview } from "./InlineDataQuickPreview";

const file = {
  file_id: "f1",
  original_name: "plate-readout.h5",
  content_type: "application/x-hdf5",
  size_bytes: 10,
  sha256: "sha",
  created_at: "2026-11-02T00:00:00Z",
} as UploadedFileRecord;

const viewer = (defaultDatasetPath: string | null) => ({
  kind: "hdf5",
  hdf5: { root_keys: ["entry", "calibration"], default_dataset_path: defaultDatasetPath },
});

const summary = {
  dataset_path: "/entry/counts",
  preview_kind: "table",
  shape: [3, 2],
  dtype: "float32",
};

const show = (api: Partial<Record<keyof ApiClient, unknown>>): void => {
  render(
    <InlineDataQuickPreview
      fileIds={["f1"]}
      uploadedFiles={[file]}
      bisqueLinksByFileId={{}}
      apiClient={api as unknown as ApiClient}
      onOpenInViewer={vi.fn()}
    />
  );
};

describe("InlineDataQuickPreview", () => {
  it("says what a file holds when it has no dataset to open on", async () => {
    show({ getUploadViewer: vi.fn().mockResolvedValue(viewer(null)) });
    expect(await screen.findByText("Holds entry, calibration")).toBeInTheDocument();
  });

  it("offers a preview that failed again, and keeps the keyboard beside it", async () => {
    const getHdf5DatasetTablePreview = vi
      .fn()
      .mockRejectedValueOnce(new Error("Request failed with status 500"))
      .mockResolvedValue({ columns: [{ key: "well", label: "Well" }], rows: [{ well: "A1" }] });
    show({
      getUploadViewer: vi.fn().mockResolvedValue(viewer("/entry/counts")),
      getHdf5DatasetSummary: vi.fn().mockResolvedValue(summary),
      getHdf5DatasetTablePreview,
    });
    const again = await screen.findByRole("button", { name: "Try again" });
    expect(
      screen.getByText("Opens on /entry/counts; the file holds entry, calibration")
    ).toBeInTheDocument();
    again.focus();
    fireEvent.click(again);
    expect(await screen.findByRole("cell", { name: "A1" })).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("status")).toBeNull());
    expect(getHdf5DatasetTablePreview).toHaveBeenCalledTimes(2);
    expect(document.activeElement).toContainElement(screen.getByRole("table"));
    expect(document.body).not.toHaveFocus();
  });
});
