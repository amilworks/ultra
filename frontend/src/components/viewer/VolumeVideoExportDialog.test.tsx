import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ApiClient, UploadVideoExportResponse } from "@/lib/api";

import { VolumeVideoExportDialog } from "./VolumeVideoExportDialog";

const queuedExport: UploadVideoExportResponse = {
  render_id: "a".repeat(64),
  status: "queued",
  mode: "time_series",
  profile: "complete",
  fps: 24,
  source_frame_count: 405,
  frames_total: 405,
  frames_completed: 0,
  sampled: false,
};

const renderDialog = (
  overrides: Partial<ComponentProps<typeof VolumeVideoExportDialog>> = {}
) => {
  const apiClient = {
    createUploadVideoExport: vi.fn().mockResolvedValue(queuedExport),
    getUploadVideoExport: vi.fn().mockResolvedValue(queuedExport),
    downloadUploadVideoExport: vi.fn(),
  } as unknown as ApiClient;
  render(
    <VolumeVideoExportDialog
      apiClient={apiClient}
      fileId="file_stack"
      originalName="brain.ome.tiff"
      zCount={300}
      tCount={405}
      currentZ={11}
      currentT={8}
      channels={[1, 3]}
      channelColors={["#000000", "#ff0000", "#000000", "#00ff00"]}
      strictScalarSlice={false}
      scalarRenderMode="intensity"
      {...overrides}
    />
  );
  return apiClient;
};

describe("VolumeVideoExportDialog", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("freezes the active scientific selectors into a complete time-series recipe", async () => {
    const apiClient = renderDialog();

    fireEvent.click(screen.getByRole("button", { name: /export video/i }));
    const sequence = within(screen.getByRole("radiogroup", { name: "Sequence" }));
    const range = within(screen.getByRole("radiogroup", { name: "Frame range" }));
    fireEvent.click(sequence.getByRole("radio", { name: "Time series" }));
    fireEvent.click(range.getByRole("radio", { name: /^Complete/ }));
    expect(sequence.getByRole("radio", { name: "Time series" })).toBeChecked();
    expect(range.getByRole("radio", { name: /^Complete/ })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: /create mp4/i }));

    await waitFor(() => {
      expect(apiClient.createUploadVideoExport).toHaveBeenCalledWith(
        "file_stack",
        expect.objectContaining({
          mode: "time_series",
          profile: "complete",
          fixed_z: 11,
          fixed_t: 8,
          channels: [1, 3],
          channel_colors: ["#ff0000", "#00ff00"],
          scalar_render_mode: "intensity",
        })
      );
    });
    expect(screen.getByText("405 of 405")).toBeInTheDocument();
  });

  it("keeps oversized axes on the bounded endpoint-preserving preview", () => {
    renderDialog({ zCount: 2401, tCount: 1 });

    fireEvent.click(screen.getByRole("button", { name: /export video/i }));

    expect(screen.getByRole("dialog", { name: "Export video" })).toBeInTheDocument();
    expect(screen.queryByRole("radio", { name: /z sweep/i })).not.toBeInTheDocument();
    expect(screen.getByText("240 frames")).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /^Complete/ })).toBeDisabled();
    expect(screen.getByText("240 of 2401")).toBeInTheDocument();
    expect(screen.getByText(/first and last source plane/i)).toBeInTheDocument();
  });

  it("shows how far the render is, then what went wrong with a way to start again", async () => {
    const apiClient = renderDialog();
    vi.mocked(apiClient.createUploadVideoExport).mockResolvedValueOnce({
      ...queuedExport,
      status: "progress",
      frames_completed: 81,
    });
    fireEvent.click(screen.getByRole("button", { name: "Export video" }));
    fireEvent.click(screen.getByRole("button", { name: "Create MP4" }));

    const bar = await screen.findByRole("progressbar", { name: "Rendering the video" });
    expect(bar).toHaveAttribute("aria-valuenow", "81");
    expect(bar).toHaveAttribute("aria-valuemax", "405");
    expect(screen.getByText("81 of 405 frames")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Create MP4" })).toBeDisabled();
  });

  it("keeps the reason a render did not start under Details, and offers it again", async () => {
    const apiClient = renderDialog();
    vi.mocked(apiClient.createUploadVideoExport).mockRejectedValueOnce(new Error("renderer: no slot"));
    fireEvent.click(screen.getByRole("button", { name: "Export video" }));
    fireEvent.click(screen.getByRole("button", { name: "Create MP4" }));

    const problem = await screen.findByRole("alert");
    expect(problem).toHaveTextContent("The video couldn’t be started");
    expect(problem).not.toHaveTextContent("renderer: no slot");
    fireEvent.click(within(problem).getByRole("button", { name: "Details" }));
    expect(problem).toHaveTextContent("renderer: no slot");
    expect(screen.getByRole("button", { name: "Try again" })).toBeEnabled();
  });
});
