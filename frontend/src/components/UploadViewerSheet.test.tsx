import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { ApiError, type ApiClient } from "@/lib/api";
import type { UploadedFileRecord, UploadViewerInfo } from "@/types";

import type { LensViewerProps } from "../lens/LensViewer";
import { preferences, setPreferences } from "../lens/preferences";
import type { Hdf5ContentsProps as Hdf5Contents } from "./viewer/hdf5/Hdf5Overview";
import {
  mergeViewerCalibrations,
  normalizeSurface,
  resolveDefaultEnhancement,
  UploadViewerSheet,
  UploadViewerWorkspace,
} from "./UploadViewerSheet";

/** What the previous viewer throws when it is next on the page. */
let shellError: Error | null = null;

vi.mock("./viewer/ImageViewerShell", () => ({
  ImageViewerShell: ({ selectedDisplayState }: { selectedDisplayState: UploadViewerInfo["display_defaults"] }) => {
    if (shellError) throw shellError;
    return (
      <div
        data-testid="image-viewer-shell"
        data-enhancement={selectedDisplayState?.enhancement}
        data-fusion={selectedDisplayState?.fusion_method}
        data-signal-floor={selectedDisplayState?.volume_signal_floor}
        data-density={selectedDisplayState?.volume_density}
        data-lighting={selectedDisplayState?.volume_lighting ? "true" : "false"}
        data-lighting-strength={selectedDisplayState?.volume_lighting_strength}
        data-view-preset={selectedDisplayState?.volume_view_preset}
        data-camera-mode={selectedDisplayState?.volume_camera_mode}
      />
    );
  },
}));

/** What the contents of an HDF5 file throw when they are next on the page. */
let dataError: Error | null = null;

vi.mock("./viewer/hdf5/Hdf5Overview", () => {
  const Contents = ({ showsMaps, ...datasets }: Partial<Hdf5Contents>) => {
    if (dataError) throw dataError;
    return (
      <>
        <p>{showsMaps === false ? "Without maps" : "With maps"}</p>
        <p>{datasets.selectedDatasetPath ?? "Nothing selected"}</p>
        <button onClick={() => datasets.onSelectedDatasetPathChange?.("/Table")}>Table</button>
      </>
    );
  };
  return {
    Hdf5Contents: Contents,
    Hdf5ViewerShell: (datasets: Partial<Hdf5Contents>) => (
      <section aria-label="HDF5 viewer">
        <Contents {...datasets} />
      </section>
    ),
  };
});

/** What Lens throws when it is next on the page. */
let lensError: Error | null = null;

vi.mock("../lens/LensViewer", () => ({
  LensViewer: ({ fileId, row, isFolder, context, data, ...on }: LensViewerProps) => {
    const { onOpened, onRefused, onNoGpu, onUsePrevious, previousName = "the previous viewer" } = on;
    if (lensError) throw lensError;
    return (
      <section aria-label="Image viewer" aria-busy={fileId === null} data-row={row.join(" ")}>
        {fileId}
        <p>{context}</p>
        <p>{isFolder ? "A folder" : "One file"}</p>
        {data ? <div role="group" aria-label="Data">{data}</div> : null}
        <button onClick={() => fileId && onOpened(fileId, [512, 512, 40], null)}>
          Finish opening
        </button>
        <button onClick={() => fileId && onOpened(fileId, [512, 512], "A3, field 2")}>
          Open a well
        </button>
        <button onClick={() => fileId && onRefused(fileId, false)}>Refuse</button>
        <button onClick={() => fileId && onRefused(fileId, true)}>Refuse as damaged</button>
        <button onClick={onNoGpu}>Give up</button>
        {onUsePrevious ? <button onClick={onUsePrevious}>Use {previousName}</button> : null}
      </section>
    );
  },
}));

beforeAll(() => {
  if (!window.matchMedia) {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: (query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        addListener: () => undefined,
        removeListener: () => undefined,
        dispatchEvent: () => false,
      }),
    });
  }
});

const pdfUpload: UploadedFileRecord = {
  file_id: "file_pdf",
  original_name: "bright-4b.pdf",
  content_type: "application/pdf",
  size_bytes: 4_250_000,
  sha256: "sha-pdf",
  created_at: "2026-06-07T12:30:00Z",
};

describe("mergeViewerCalibrations", () => {
  it("unions selection deltas without allowing an older revision to win", () => {
    const provenance = {
      method: "otsu-256-v1" as const,
      value: 120,
      domain: "raw" as const,
      foreground: "above" as const,
      channel: 0,
      t: 0,
      sample_scope: "volume" as const,
      sample_count: 8,
      sampling_algorithm: "scalar-profile-otsu-256-v1",
      sampling_strategy: "exact" as const,
      z_samples: [0, 1],
      source_sha256: "source-sha",
      bins: 256,
    };
    const selection = (revision: number, threshold: number, t = 0) => ({
      revision,
      channel: 0,
      t,
      render_mode: "mask" as const,
      threshold_method: "manual" as const,
      threshold_value: threshold,
      threshold_foreground: "above" as const,
      threshold_provenance: { ...provenance, t },
    });
    const current = {
      version: 1 as const,
      source_sha256: "source-sha",
      selections: { "c0:t0": selection(2, 140) },
    };
    const merged = mergeViewerCalibrations(current, {
      version: 1,
      source_sha256: "source-sha",
      selections: {
        "c0:t0": selection(1, 130),
        "c0:t1": selection(1, 220, 1),
      },
    });

    expect(merged?.selections["c0:t0"]).toMatchObject({
      revision: 2,
      threshold_value: 140,
    });
    expect(merged?.selections["c0:t1"]).toMatchObject({
      revision: 1,
      threshold_value: 220,
    });
  });
});

describe("UploadViewerWorkspace PDF uploads", () => {
  const renderWorkspace = (file: UploadedFileRecord) => {
    const getUploadViewer = vi.fn(async () => {
      throw new Error("PDF uploads should not load scientific image metadata");
    });
    const uploadDisplayUrl = vi.fn(
      (fileId: string) => `https://ultra.example.org/v2/uploads/${fileId}/display`
    );
    const apiClient = {
      getUploadViewer,
      uploadDisplayUrl,
    } as unknown as ApiClient;

    render(
      <UploadViewerWorkspace
        uploadedFiles={[file]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
        active
      />
    );

    return { getUploadViewer };
  };

  it("renders a PDF reader without hydrating the scientific image viewer", async () => {
    const { getUploadViewer } = renderWorkspace(pdfUpload);

    expect(await screen.findByRole("region", { name: "PDF reader" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1, name: "bright-4b.pdf" })).toBeInTheDocument();
    expect(screen.getByText("Document · PDF · 4.1 MB")).toBeInTheDocument();
    expect(screen.getByTitle("PDF viewer for bright-4b.pdf")).toHaveAttribute(
      "src",
      "https://ultra.example.org/v2/uploads/file_pdf/display"
    );
    expect(getUploadViewer).not.toHaveBeenCalled();
  });

  it("uses the PDF reader for legacy records with a PDF extension", async () => {
    const { getUploadViewer } = renderWorkspace({
      ...pdfUpload,
      content_type: "application/octet-stream",
    });

    expect(await screen.findByRole("region", { name: "PDF reader" })).toBeInTheDocument();
    expect(getUploadViewer).not.toHaveBeenCalled();
  });
});

describe("UploadViewerWorkspace unsupported Office documents", () => {
  it.each([
    ["report.doc", "application/msword"],
    ["report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
    ["slides.ppt", "application/vnd.ms-powerpoint"],
    ["slides.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"],
  ])("renders %s as download-only without probing the image engine", async (originalName, contentType) => {
    const getUploadViewer = vi.fn(async () => {
      throw new Error("Office documents must not load scientific image metadata");
    });
    const resourceDownloadUrl = vi.fn(
      (fileId: string) => `https://ultra.example.org/v2/resources/${fileId}/download`
    );
    const fileId = `file_${originalName.replace(".", "_")}`;
    const apiClient = {
      getUploadViewer,
      resourceDownloadUrl,
    } as unknown as ApiClient;

    render(
      <UploadViewerWorkspace
        uploadedFiles={[
          {
            file_id: fileId,
            original_name: originalName,
            content_type: contentType,
            size_bytes: 2048,
            sha256: `sha-${fileId}`,
            created_at: "2026-06-08T00:00:00Z",
          },
        ]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
        active
      />
    );

    expect(
      await screen.findByRole("region", { name: "Office document download" })
    ).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1, name: originalName })).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { level: 2, name: "Document preview unavailable" })
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Download original" })).toHaveAttribute(
      "href",
      `https://ultra.example.org/v2/resources/${fileId}/download`
    );
    expect(resourceDownloadUrl).toHaveBeenCalledWith(fileId);
    expect(getUploadViewer).not.toHaveBeenCalled();
  });

  it("also short-circuits a legacy generic-MIME Office record by extension", async () => {
    const getUploadViewer = vi.fn();
    const apiClient = {
      getUploadViewer,
      resourceDownloadUrl: vi.fn(() => "/v2/resources/file_legacy_doc/download"),
    } as unknown as ApiClient;

    render(
      <UploadViewerWorkspace
        uploadedFiles={[
          {
            file_id: "file_legacy_doc",
            original_name: "legacy.DOCX",
            content_type: "application/octet-stream",
            size_bytes: 1024,
            sha256: "sha-legacy-doc",
            created_at: "2026-06-08T00:00:00Z",
          },
        ]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
        active
      />
    );

    expect(
      await screen.findByRole("region", { name: "Office document download" })
    ).toBeInTheDocument();
    expect(getUploadViewer).not.toHaveBeenCalled();
  });
});

describe("UploadViewerWorkspace open files", () => {
  const refusal = (status: number, error: string) =>
    new ApiError(`Request failed with status ${status}`, status, { error });
  const apiClient = {
    getUploadViewer: vi.fn(async () => {
      throw refusal(415, "engine: no reader for this file");
    }),
    uploadDisplayUrl: (fileId: string) => `/v2/uploads/${fileId}/display`,
    resourceDownloadUrl: (fileId: string) => `/v2/resources/${fileId}/download`,
  } as unknown as ApiClient;
  const second: UploadedFileRecord = { ...pdfUpload, file_id: "file_pdf_2", original_name: "supplement.pdf" };

  it("says one thing when no file is open, and goes to Resources", () => {
    const onOpenResources = vi.fn();
    const onFileChange = vi.fn();
    render(
      <UploadViewerWorkspace
        uploadedFiles={[]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
        onOpenResources={onOpenResources}
        onFileChange={onFileChange}
      />
    );
    expect(screen.getByRole("heading", { level: 1, name: "Lens" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 2, name: "Open a file from Resources" })).toBeInTheDocument();
    expect(screen.queryByRole("tablist", { name: "Open files" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Open Resources" }));
    expect(onOpenResources).toHaveBeenCalledTimes(1);
    expect(onFileChange).toHaveBeenLastCalledWith(null, null);
  });

  it("offers no button to Resources where the call site has none", () => {
    render(<UploadViewerWorkspace uploadedFiles={[]} bisqueLinksByFileId={{}} apiClient={apiClient} />);
    expect(screen.getByRole("heading", { name: "Open a file from Resources" })).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("draws no strip for one file", () => {
    render(<UploadViewerWorkspace uploadedFiles={[pdfUpload]} bisqueLinksByFileId={{}} apiClient={apiClient} />);
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
    expect(screen.getAllByRole("heading").map((heading) => heading.textContent)).toEqual(["bright-4b.pdf"]);
  });

  it("switches between several files, and tells the shell which one is on screen", () => {
    const onFileChange = vi.fn();
    render(
      <UploadViewerWorkspace
        uploadedFiles={[pdfUpload, second]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
        onFileChange={onFileChange}
      />
    );
    const files = within(screen.getByRole("tablist", { name: "Open files" }));
    expect(files.getAllByRole("tab").map((tab) => tab.textContent)).toEqual(["bright-4b.pdf", "supplement.pdf"]);
    expect(onFileChange).toHaveBeenLastCalledWith("bright-4b.pdf", "Document · PDF · 4.1 MB");

    fireEvent.mouseDown(files.getByRole("tab", { name: "supplement.pdf" }));
    expect(files.getByRole("tab", { name: "supplement.pdf" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("heading", { level: 1, name: "supplement.pdf" })).toBeInTheDocument();
    expect(screen.getByTitle("PDF viewer for supplement.pdf")).toBeInTheDocument();
    expect(onFileChange).toHaveBeenLastCalledWith("supplement.pdf", "Document · PDF · 4.1 MB");
  });

  it("says when a file cannot be opened, with the reason under Details, and asks again", async () => {
    const image: UploadedFileRecord = {
      ...pdfUpload,
      file_id: "file_tif",
      original_name: "scan.tif",
      content_type: "image/tiff",
    };
    render(
      <UploadViewerWorkspace
        uploadedFiles={[image]}
        bisqueLinksByFileId={{
          file_tif: { clientViewUrl: "https://bisque.example.org/view", resourceUri: "", imageServiceUrl: null },
        }}
        apiClient={apiClient}
      />
    );
    const problem = await screen.findByRole("alert");
    expect(problem).toHaveTextContent("This file couldn’t be opened");
    fireEvent.click(within(problem).getByRole("button", { name: "Details" }));
    expect(problem).toHaveTextContent("engine: no reader for this file");

    const ask = vi.mocked(apiClient.getUploadViewer);
    const asked = ask.mock.calls.length;
    ask.mockRejectedValueOnce(refusal(500, "open /srv/uploads/scan.tif: input/output error"));
    fireEvent.click(within(problem).getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(ask.mock.calls.length).toBe(asked + 1));

    // Where the server keeps its files is not for people.
    const second = await screen.findByRole("alert");
    fireEvent.click(within(second).getByRole("button", { name: "Details" }));
    expect(second).toHaveTextContent("Request failed with status 500");
    expect(second).not.toHaveTextContent("/srv");

    fireEvent.click(within(second).getByRole("button", { name: "Open in the BisQue viewer" }));
    expect(screen.getByRole("region", { name: "BisQue viewer" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open in BisQue tab" })).toHaveAttribute(
      "href",
      "https://bisque.example.org/view"
    );
  });

  it("opens the BisQue viewer for a file the engine cannot decode", async () => {
    const undecodable = {
      kind: "unsupported",
      file_id: "file_lif",
      original_name: "stack.lif",
      decodable: false,
      message: "This Leica container could not be decoded.",
      axis_sizes: { T: 1, C: 1, Z: 1, Y: 1, X: 1 },
      selected_indices: { T: 0, C: 0, Z: 0 },
      viewer: { available_surfaces: [], default_surface: "2d" },
    } as unknown as UploadViewerInfo;
    render(
      <UploadViewerWorkspace
        uploadedFiles={[
          { ...pdfUpload, file_id: "file_lif", original_name: "stack.lif", content_type: "application/octet-stream" },
        ]}
        bisqueLinksByFileId={{
          file_lif: { clientViewUrl: "https://bisque.example.org/view", resourceUri: "", imageServiceUrl: null },
        }}
        apiClient={{ ...apiClient, getUploadViewer: vi.fn(async () => undecodable) } as unknown as ApiClient}
      />
    );
    expect(await screen.findByText("This Leica container could not be decoded.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: "BisQue" }));
    expect(screen.getByTitle("BisQue resource stack.lif")).toHaveAttribute("src", "https://bisque.example.org/view");
    expect(screen.queryByText("This Leica container could not be decoded.")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: "Ultra" }));
    expect(screen.getByText("This Leica container could not be decoded.")).toBeInTheDocument();
  });

  it("keeps the line of the controls while a file opens, so the picture comes in where the wait was", () => {
    const { container } = render(
      <UploadViewerWorkspace
        uploadedFiles={[{ ...pdfUpload, file_id: "file_tif", original_name: "scan.tif", content_type: "image/tiff" }]}
        bisqueLinksByFileId={{}}
        apiClient={{ ...apiClient, getUploadViewer: () => new Promise(() => {}) } as unknown as ApiClient}
      />
    );
    const wait = container.querySelector(".viewer-panes[aria-busy='true']");
    expect(wait?.previousElementSibling).toHaveClass("viewer-surface-toolbar");
    expect(wait?.previousElementSibling?.firstElementChild).toHaveClass("h-(--control)");
    // It leaves room for the panel, as the viewer does that goes on with the wait. For a file without
    // one the picture will be wider, so the ground comes only with the words.
    expect(wait).toHaveAttribute("data-viewer-panel", "true");
    expect(wait?.firstElementChild).toHaveClass("viewer-stage-wait");
  });

  it("says in the sheet's title line what the page says in its header: the name and the size", () => {
    render(
      <UploadViewerSheet
        open
        onOpenChange={() => {}}
        uploadedFiles={[pdfUpload]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
      />
    );
    const sheet = screen.getByRole("dialog", { name: "bright-4b.pdf" });
    const title = within(sheet).getByRole("heading", { name: "bright-4b.pdf" });
    expect(title.parentElement).toHaveTextContent("bright-4b.pdfDocument · PDF · 4.1 MB");
    // Not the button that closes it: from here a viewer takes the focus, whose keys act on the
    // file.
    expect(sheet).toHaveFocus();
  });

  it("lets the focus arrive, also if something disappears while it is on its way", async () => {
    render(
      <UploadViewerSheet
        open
        onOpenChange={() => {}}
        uploadedFiles={[pdfUpload]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
      />
    );
    const sheet = screen.getByRole("dialog");
    const close = within(sheet).getByRole("button", { name: "Close" });
    const next = within(sheet).getByRole("link");
    const marks = [1, 2].map(() => sheet.appendChild(document.createElement("i")));
    // Nothing has the focus while a browser moves it.
    act(() => sheet.blur());
    await act(async () => {
      fireEvent.focusOut(close, { relatedTarget: next });
      marks.forEach((mark) => mark.remove());
    });
    expect(next).toHaveFocus();
    act(() => sheet.focus());
    expect(sheet).toHaveFocus();
  });

  it("does not send the focus out of the sheet, from where it would come back for ever", async () => {
    render(
      <UploadViewerSheet
        open
        onOpenChange={() => {}}
        uploadedFiles={[pdfUpload]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
      />
    );
    const sheet = screen.getByRole("dialog");
    const outside = document.createElement("button");
    outside.focus = vi.fn();
    act(() => sheet.blur());
    await act(async () => void fireEvent.focusOut(sheet, { relatedTarget: outside }));
    expect(sheet).toHaveFocus();
    expect(outside.focus).not.toHaveBeenCalled();
  });
});

describe("UploadViewerWorkspace with Lens", () => {
  const scan: UploadedFileRecord = {
    ...pdfUpload,
    file_id: "file_scan",
    original_name: "scan.tif",
    content_type: "image/tiff",
  };
  const cells: UploadedFileRecord = { ...scan, file_id: "file_cells", original_name: "cells.tif" };
  /** What the image service answers when it does not know the size of a file. */
  const infoAbout = (file: UploadedFileRecord, more: Partial<UploadViewerInfo> = {}) =>
    ({
      kind: "image",
      file_id: file.file_id,
      original_name: file.original_name,
      axis_sizes: { T: 1, C: 1, Z: 1, Y: 1, X: 1 },
      selected_indices: { T: 0, C: 0, Z: 0 },
      is_volume: false,
      viewer: { available_surfaces: ["2d"], default_surface: "2d" },
      lens: { supported: true },
      ...more,
    }) as unknown as UploadViewerInfo;
  const workspace = (
    files: UploadedFileRecord[],
    getUploadViewer: ApiClient["getUploadViewer"]
  ) => {
    const onFileChange = vi.fn();
    const url = (fileId: string) => `/files/${fileId}`;
    const client = {
      getUploadViewer,
      resourceDownloadUrl: url,
      resourceThumbnailUrl: url,
      uploadDisplayUrl: url,
    };
    render(
      <UploadViewerWorkspace
        uploadedFiles={files}
        bisqueLinksByFileId={{}}
        apiClient={client as unknown as ApiClient}
        onFileChange={onFileChange}
      />
    );
    return { onFileChange };
  };
  const open = (more?: Partial<UploadViewerInfo>) =>
    workspace([scan], async () => infoAbout(scan, more));
  const lens = () => screen.findByRole("region", { name: "Image viewer" });
  const previousViewer = () => screen.findByTestId("image-viewer-shell");
  const wayBack = () => screen.queryByRole("button", { name: "Use the new viewer" });
  const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));

  afterEach(() => {
    cleanup(); // Whatever is on the page would follow the preference.
    setPreferences({ usesPrevious: false });
    lensError = null;
    shellError = null;
    dataError = null;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("opens there what its engine can read", async () => {
    open();
    expect(await lens()).toHaveTextContent("file_scan");
    expect(wayBack()).not.toBeInTheDocument();
  });

  it.each([
    ["one file", { supported: true, format: "nifti" }, "scan.nii", "One file"],
    ["a store by its name", { supported: true }, "cells.ome.zarr", "A folder"],
    ["a store with another name", { supported: true, format: "ome-zarr" }, "cells", "A folder"],
  ])("knows %s", async (_what, support, name, said) => {
    const file = { ...scan, original_name: name };
    workspace([file], async () => infoAbout(file, { lens: support }));
    expect(await lens()).toHaveTextContent(said);
  });

  it.each([
    ["cannot read", { supported: false, reason: "too many dimensions" }],
    ["is not asked about, because the server has it switched off", undefined],
  ])("opens in the previous viewer what the engine %s", async (_why, support) => {
    open({ lens: support });
    expect(await previousViewer()).toBeInTheDocument();
    expect(wayBack()).not.toBeInTheDocument();
  });

  it("opens in the previous viewer, without a word, a file that is too much for it", async () => {
    open();
    await lens();
    press("Refuse");
    expect(await previousViewer()).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(wayBack()).not.toBeInTheDocument();
  });

  it("tries the next file there after it has refused one", async () => {
    workspace([scan, cells], async (id) => infoAbout(id === "file_cells" ? cells : scan));
    await lens();
    press("Refuse");
    await previousViewer();
    fireEvent.mouseDown(screen.getByRole("tab", { name: "cells.tif" }));
    expect(await lens()).toHaveTextContent("file_cells");
  });

  it("says of a damaged file that the previous viewer may not show it correctly", async () => {
    const words = "This file is damaged and may not be shown correctly.";
    const show = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }));
    workspace([scan, cells], async (id) => infoAbout(id === "file_cells" ? cells : scan));
    await lens();
    press("Refuse as damaged");
    await previousViewer();
    expect(screen.getByRole("status")).toHaveTextContent(words);
    show("cells.tif");
    await lens();
    expect(screen.queryByText(words)).not.toBeInTheDocument();
    press("Refuse");
    await previousViewer();
    expect(screen.queryByText(words)).not.toBeInTheDocument();
    show("scan.tif");
    expect(await previousViewer()).toBeInTheDocument();
    expect(screen.getByText(words)).toBeInTheDocument();
  });

  it("does not try again with every file whether there is a GPU", async () => {
    workspace([scan, cells], async (id) => infoAbout(id === "file_cells" ? cells : scan));
    await lens();
    press("Give up");
    await previousViewer();
    fireEvent.mouseDown(screen.getByRole("tab", { name: "cells.tif" }));
    expect(await previousViewer()).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Image viewer" })).not.toBeInTheDocument();
    expect(wayBack()).not.toBeInTheDocument();
  });

  it("says in place of the picture that it could not be loaded, and loads the page again", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const reload = vi.fn();
    vi.stubGlobal("location", { ...window.location, reload });
    lensError = new Error("Failed to fetch dynamically imported module: /lens.js");
    open();
    expect(await screen.findByRole("alert")).toHaveTextContent("The viewer couldn’t be loaded");
    expect(screen.getByRole("heading", { name: "scan.tif" })).toBeInTheDocument();
    press("Try again");
    expect(reload).toHaveBeenCalledOnce();
  });

  it("can be started again if it breaks, and takes nothing else with it", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    lensError = new Error("undefined is not a function");
    workspace([scan, cells], async (id) => infoAbout(id === "file_cells" ? cells : scan));
    expect(await screen.findByRole("alert")).toHaveTextContent("The picture stopped working");
    lensError = null;
    press("Try again");
    expect(await lens()).toHaveTextContent("file_scan");
  });

  it("leaves the way to the next file and to the previous viewer when it breaks", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    lensError = new Error("undefined is not a function");
    workspace([scan, cells], async (id) => infoAbout(id === "file_cells" ? cells : scan));
    await screen.findByRole("alert");
    press("Use the previous viewer");
    expect(await previousViewer()).toBeInTheDocument();
    press("Use the new viewer");
    await screen.findByRole("alert");
    lensError = null;
    fireEvent.mouseDown(screen.getByRole("tab", { name: "cells.tif" }));
    expect(await lens()).toHaveTextContent("file_cells");
  });

  it("is there when the previous viewer breaks, which takes nothing else with it", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    setPreferences({ usesPrevious: true });
    shellError = new Error("undefined is not a function");
    workspace([scan, cells], async (id) => infoAbout(id === "file_cells" ? cells : scan));
    expect(await screen.findByRole("alert")).toHaveTextContent("The viewer stopped working");
    expect(screen.getByRole("heading", { name: "scan.tif" })).toBeInTheDocument();
    shellError = null;
    press("Try again");
    expect(await previousViewer()).toBeInTheDocument();
    shellError = new Error("undefined is not a function");
    fireEvent.mouseDown(screen.getByRole("tab", { name: "cells.tif" }));
    await screen.findByRole("alert");
    press("Use the new viewer");
    expect(await lens()).toHaveTextContent("file_cells");
  });

  it("hears which files are pictures, and leaves out those that it does not show", async () => {
    const notes = { ...scan, file_id: "file_notes", original_name: "notes.txt", content_type: "text/plain" };
    const grains = { ...scan, file_id: "file_grains", original_name: "grains.h5" };
    workspace([scan, pdfUpload, notes, cells, grains], async (id) =>
      infoAbout(
        id === "file_cells" ? cells : id === "file_grains" ? grains : scan,
        id === "file_grains" ? { kind: "hdf5", lens: { supported: false } } : {}
      )
    );
    const row = async () => (await lens()).dataset.row;
    expect(await row()).toBe("file_scan file_cells file_grains");
    fireEvent.mouseDown(screen.getByRole("tab", { name: "grains.h5" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Image viewer" })).toBeNull());
    fireEvent.mouseDown(screen.getByRole("tab", { name: "cells.tif" }));
    expect(await row()).toBe("file_scan file_cells");
    press("Refuse");
    fireEvent.mouseDown(screen.getByRole("tab", { name: "scan.tif" }));
    expect(await row()).toBe("file_scan");
  });

  it("remembers who prefers the previous viewer, and offers the way back", async () => {
    open();
    await lens();
    press("Use the previous viewer");
    expect(await previousViewer()).toBeInTheDocument();
    expect(preferences.get().usesPrevious).toBe(true);
    expect(wayBack()).toHaveFocus();

    press("Use the new viewer");
    expect(await lens()).toBeInTheDocument();
    expect(preferences.get().usesPrevious).toBe(false);
  });

  it("opens there what nothing else can show, whoever prefers what", async () => {
    setPreferences({ usesPrevious: true });
    open({ kind: "unsupported", decodable: false });
    expect(await lens()).toBeInTheDocument();
    const leave = screen.queryByRole("button", { name: "Use the previous viewer" });
    expect(leave).not.toBeInTheDocument();
    press("Refuse");
    expect(await screen.findByRole("link", { name: "Download original" })).toBeInTheDocument();
  });

  it("offers a store that nothing can show as a zip", async () => {
    const store = { ...scan, original_name: "scan.ome.zarr" };
    const info = { kind: "unsupported", decodable: false, lens: { supported: false } } as const;
    workspace([store], async () => infoAbout(store, info as Partial<UploadViewerInfo>));
    expect(await screen.findByRole("link", { name: "Download as zip" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Download original" })).not.toBeInTheDocument();
  });

  it("says how large a file is once that is known, and nothing wrong before", async () => {
    const { onFileChange } = open();
    expect(await lens()).toHaveTextContent("TIF · 4.1 MB");
    expect(onFileChange).toHaveBeenLastCalledWith("scan.tif", "TIF · 4.1 MB");
    press("Finish opening");
    expect(await lens()).toHaveTextContent("Volume · 512 × 512 × 40 vox");
    expect(onFileChange).toHaveBeenLastCalledWith("scan.tif", "Volume · 512 × 512 × 40 vox");
    expect(onFileChange.mock.calls.flat()).not.toContainEqual(expect.stringContaining("1 × 1"));
    press("Open a well");
    const context = "A3, field 2 · Image · 512 × 512 px";
    expect(onFileChange).toHaveBeenLastCalledWith("scan.tif", context);
  });

  it("stays on the page between two files, so that nothing jumps", async () => {
    let answer: (info: UploadViewerInfo) => void = () => {};
    const aboutCells = new Promise<UploadViewerInfo>((resolve) => (answer = resolve));
    workspace([scan, cells], async (id) => (id === "file_cells" ? aboutCells : infoAbout(scan)));
    const viewer = await lens();
    expect(viewer).toHaveTextContent("file_scan");
    fireEvent.mouseDown(screen.getByRole("tab", { name: "cells.tif" }));
    expect(viewer).toHaveAttribute("aria-busy", "true");
    expect(viewer).not.toHaveTextContent("file_scan");
    answer(infoAbout(cells));
    await waitFor(() => expect(viewer).toHaveTextContent("file_cells"));
    expect(viewer).toBeInTheDocument();
  });

  describe("and a video", () => {
    const film = { ...scan, file_id: "file_film", original_name: "film.mp4", content_type: "video/mp4" };
    const infoAboutFilm = (lens: UploadViewerInfo["lens"]) =>
      // The image service has nothing to say about videos.
      infoAbout(film, { kind: "unsupported", decodable: false, lens });
    const silent = { supported: true, format: "video" };
    const openFilm = (lens: UploadViewerInfo["lens"]) =>
      workspace([film], async () => infoAboutFilm(lens));
    const player = () => screen.findByRole("region", { name: "Video player" });
    const steps = () => screen.queryByRole("button", { name: "Step through frames" });

    it("opens there if it is silent, and says how large its pictures are", async () => {
      openFilm(silent);
      expect(await lens()).toHaveTextContent("file_film");
      press("Open a well");
      expect(await lens()).toHaveTextContent("Video · 512 × 512 px · 4.1 MB");
    });

    it("opens in the player if there is something to hear, with a way there and back", async () => {
      openFilm({ ...silent, has_sound: true });
      await player();
      // Nobody waits for the picture of a video that is played.
      expect(screen.queryByRole("region", { name: "Image viewer" })).not.toBeInTheDocument();
      press("Step through frames");
      expect(await lens()).toHaveTextContent("file_film");
      press("Use the player");
      await player();
      expect(steps()).toHaveFocus();
      // It says nothing about pictures.
      expect(preferences.get().usesPrevious).toBe(false);
      expect(wayBack()).not.toBeInTheDocument();
    });

    it("opens in the player for who prefers the previous viewer, until they say otherwise", async () => {
      setPreferences({ usesPrevious: true });
      openFilm(silent);
      await player();
      press("Step through frames");
      expect(await lens()).toHaveTextContent("file_film");
      expect(preferences.get().usesPrevious).toBe(true);
      expect(screen.queryByText(/The previous viewer can’t show/)).toBeNull();
    });

    it.each([
      ["that its engine cannot read", { supported: false, reason: "data_type" }],
      ["of a server that has it switched off", undefined],
    ])("only has the player %s", async (_which, support) => {
      openFilm(support);
      await player();
      expect(steps()).not.toBeInTheDocument();
    });

    it("has the player if this browser does not decode it for Lens", async () => {
      openFilm(silent);
      await lens();
      press("Refuse");
      await player();
      expect(steps()).not.toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });

    it("has the player if the server says nothing about it", async () => {
      workspace([film], async () => Promise.reject(new Error("503")));
      await player();
      expect(steps()).not.toBeInTheDocument();
    });

    it("is beside the pictures in the row, unless it is played", async () => {
      const song = { ...film, file_id: "file_song", original_name: "song.mp4" };
      const about: Record<string, UploadViewerInfo> = {
        file_scan: infoAbout(scan),
        file_film: infoAboutFilm(silent),
        file_song: { ...infoAboutFilm({ ...silent, has_sound: true }), file_id: "file_song" },
      };
      workspace([scan, film, song], async (id) => about[id]);
      const show = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }));
      await lens();
      show("song.mp4");
      await player();
      show("film.mp4");
      expect((await lens()).dataset.row).toBe("file_scan file_film");
    });
  });

  describe("and an HDF5 file", () => {
    const grains: UploadedFileRecord = { ...scan, file_id: "file_h5", original_name: "grains.h5" };
    const openGrains = (lens: UploadViewerInfo["lens"]) =>
      workspace([grains, scan], async (id) =>
        id === "file_scan"
          ? infoAbout(scan)
          : infoAbout(grains, { kind: "hdf5", hdf5: {} as UploadViewerInfo["hdf5"], lens })
      );
    const pictures = { supported: true, format: "hdf5" };
    const data = () => screen.findByRole("group", { name: "Data" });
    const hdf5Viewer = () => screen.findByRole("region", { name: "HDF5 viewer" });

    it("shows its pictures there, and all else that is in it as its data", async () => {
      openGrains(pictures);
      expect(await lens()).toHaveTextContent("file_h5");
      expect(await screen.findByText("Without maps")).toBeInTheDocument();
      expect(await data()).toHaveTextContent("Without maps");
      fireEvent.mouseDown(screen.getByRole("tab", { name: "scan.tif" }));
      await waitFor(() => expect(screen.queryByRole("group", { name: "Data" })).toBeNull());
      expect(await lens()).toHaveTextContent("file_scan");
    });

    it("stays in the previous viewer if it has no pictures, or if they cannot be read", async () => {
      openGrains({ supported: false, reason: "format" });
      expect(await hdf5Viewer()).toHaveTextContent("With maps");
      expect(wayBack()).not.toBeInTheDocument();
    });

    it("goes there if Lens refuses it after all", async () => {
      openGrains(pictures);
      await data();
      press("Refuse");
      expect(await hdf5Viewer()).toBeInTheDocument();
    });

    it("keeps the dataset that was chosen when somebody goes from one viewer to the other", async () => {
      openGrains(pictures);
      expect(await data()).toHaveTextContent("Nothing selected");
      press("Table");
      expect(await data()).toHaveTextContent("/Table");
      press("Use the previous viewer");
      expect(await hdf5Viewer()).toHaveTextContent("/Table");
      press("Use the new viewer");
      expect(await data()).toHaveTextContent("/Table");
    });

    it("says that its data is missing if the server could not read it, and asks again beside the pictures", async () => {
      const lens = { supported: true, format: "hdf5" };
      const whole = infoAbout(grains, { kind: "hdf5", hdf5: {} as UploadViewerInfo["hdf5"], lens });
      let answer: (info: UploadViewerInfo) => void = () => undefined;
      const ask = vi.fn<ApiClient["getUploadViewer"]>();
      ask.mockResolvedValueOnce(infoAbout(grains, { lens }));
      ask.mockRejectedValueOnce(new ApiError("away", 502, {}));
      ask.mockImplementationOnce(() => new Promise((resolve) => (answer = resolve)));
      workspace([grains], ask);
      const pictures = await screen.findByRole("region", { name: "Image viewer" });
      for (const more of [1, 2]) {
        expect(await data()).toHaveTextContent("The data couldn’t be loaded");
        screen.getByRole("button", { name: "Try again" }).focus();
        await act(async () => press("Try again"));
        expect(ask).toHaveBeenCalledTimes(1 + more);
        expect(ask).toHaveBeenLastCalledWith("file_h5", { copy: "optional" });
        expect(document.body).not.toHaveFocus();
      }
      expect(await data()).toHaveTextContent("Loading the data");
      await act(async () => answer(whole));
      expect(await screen.findByText("Without maps")).toBeInTheDocument();
      expect(pictures).toBeInTheDocument();
    });

    it("has no page for data that nobody can read", async () => {
      workspace([grains], async () =>
        infoAbout(grains, { kind: "unsupported", decodable: false, lens: pictures })
      );
      expect(await lens()).toHaveTextContent("file_h5");
      expect(screen.queryByRole("group", { name: "Data" })).not.toBeInTheDocument();
    });

    it("goes on showing its pictures when its data cannot be shown", async () => {
      vi.spyOn(console, "error").mockImplementation(() => {});
      dataError = new Error("undefined is not a function");
      openGrains(pictures);
      expect(await screen.findByRole("alert")).toHaveTextContent("The data couldn’t be shown");
      expect(await lens()).toHaveTextContent("file_h5");
      dataError = null;
      press("Try again");
      expect(await data()).toHaveTextContent("Without maps");
    });
  });

  describe("and a file without a copy for the previous viewer", () => {
    const optional = { copy: "optional" };
    const forLens = infoAbout(scan, { lens: { supported: true, only: true } });
    const forBoth = infoAbout(scan, {
      display_defaults: { enhancement: "f" } as UploadViewerInfo["display_defaults"],
    });
    const isPreparing: Partial<UploadViewerInfo> = {
      kind: "unsupported",
      decodable: false,
      preparing: "previous",
    };
    const answers = (...infos: (UploadViewerInfo | Error)[]) => {
      const ask = vi.fn<ApiClient["getUploadViewer"]>();
      for (const info of infos) {
        if (info instanceof Error) ask.mockRejectedValueOnce(info);
        else ask.mockResolvedValueOnce(info);
      }
      workspace([scan], ask);
      return ask;
    };
    const panel = () => screen.queryByRole("region", { name: "File preparation" });
    const pass = (seconds: number) =>
      act(async () => void (await vi.advanceTimersByTimeAsync(seconds * 1000)));

    afterEach(() => void vi.useRealTimers());

    it("says to the server who needs one", async () => {
      const ask = answers(forLens);
      expect(await lens()).toHaveTextContent("file_scan");
      expect(ask.mock.calls).toEqual([["file_scan", optional]]);
    });

    it("says so before anything is on the page if somebody prefers the previous viewer", async () => {
      setPreferences({ usesPrevious: true });
      const ask = answers(forBoth);
      expect(await previousViewer()).toHaveAttribute("data-enhancement", "f");
      expect(ask.mock.calls).toEqual([["file_scan", undefined]]);
    });

    it("asks again when somebody changes to the previous viewer, with the way back at hand", async () => {
      const ask = answers(forLens);
      let answer: (info: UploadViewerInfo) => void = () => undefined;
      ask.mockImplementationOnce(() => new Promise((resolve) => (answer = resolve)));
      await lens();
      press("Use the previous viewer");
      expect(screen.queryByRole("region", { name: "Image viewer" })).not.toBeInTheDocument();
      expect(document.querySelector(".viewer-panes[aria-busy='true']")).toBeInTheDocument();
      expect(wayBack()).toHaveFocus();
      expect(ask.mock.calls).toEqual([["file_scan", optional], ["file_scan", undefined]]);

      await act(async () => answer(forBoth));
      // What it shows at first comes from the answer that was meant for it.
      expect(await previousViewer()).toHaveAttribute("data-enhancement", "f");
      expect(wayBack()).toHaveFocus();
      press("Use the new viewer");
      expect(await lens()).toHaveTextContent("file_scan");
      expect(ask).toHaveBeenCalledTimes(2);
    });

    it.each(["Refuse", "Give up"])("asks again if Lens cannot show it: %s", async (reason) => {
      const ask = answers(forLens, forBoth);
      await lens();
      press(reason);
      expect(await previousViewer()).toHaveAttribute("data-enhancement", "f");
      expect(ask.mock.calls).toEqual([["file_scan", optional], ["file_scan", undefined]]);
    });

    it.each([
      ["is away", new ApiError("away", 502, {})],
      ["cannot be reached", new TypeError("Failed to fetch")],
    ])("keeps the way back if the server %s when it is asked for the previous viewer", async (_what, error) => {
      const ask = answers(forLens, error, error, forBoth);
      await lens();
      press("Use the previous viewer");
      expect(await screen.findByRole("alert")).toHaveTextContent("This file couldn’t be opened");
      press("Use the new viewer");
      expect(await lens()).toHaveTextContent("file_scan");
      expect(ask).toHaveBeenCalledTimes(2);
      // What went wrong before does not count.
      press("Use the previous viewer");
      expect(await screen.findByRole("alert")).toBeInTheDocument();
      expect(ask).toHaveBeenCalledTimes(3);
      press("Try again");
      expect(await previousViewer()).toHaveAttribute("data-enhancement", "f");
      expect(wayBack()).toBeInTheDocument();
    });

    it("lets somebody who prefers the previous viewer try the new one if the server is away", async () => {
      setPreferences({ usesPrevious: true });
      const ask = answers(new ApiError("away", 504, {}), forLens);
      expect(await screen.findByRole("alert")).toBeInTheDocument();
      press("Use the new viewer");
      expect(await lens()).toHaveTextContent("file_scan");
      expect(ask.mock.calls).toEqual([["file_scan", undefined], ["file_scan", optional]]);
    });

    it("does not let them try it if the file has gone", async () => {
      setPreferences({ usesPrevious: true });
      answers(new ApiError("gone", 404, { error: "file not found" }));
      expect(await screen.findByRole("alert")).toBeInTheDocument();
      expect(wayBack()).not.toBeInTheDocument();
    });

    it("offers neither a try nor a way back once Lens has refused the file", async () => {
      const ask = answers(forLens, new ApiError("away", 502, {}), forBoth);
      await lens();
      press("Refuse");
      expect(await screen.findByRole("alert")).toBeInTheDocument();
      expect(wayBack()).not.toBeInTheDocument();
      press("Try again");
      expect(await previousViewer()).toBeInTheDocument();
      expect(ask).toHaveBeenCalledTimes(3);
    });

    it.each<[string, Partial<UploadViewerInfo>]>([
      ["there is no copy", { kind: "unsupported", decodable: false }],
      ["only Lens could show the copy", { kind: "unsupported", decodable: false, preparing: "lens" }],
    ])("says why Lens is still there: %s", async (_why, more) => {
      const ask = answers(forLens, infoAbout(scan, more));
      await lens();
      expect(screen.queryByRole("status")).not.toBeInTheDocument();
      press("Use the previous viewer");
      expect(wayBack()).toHaveFocus();
      expect(await lens()).toHaveTextContent("file_scan");
      expect(screen.getByRole("status")).toHaveTextContent("The previous viewer can’t show this file.");
      expect(screen.getByRole("region", { name: "Scientific viewer workspace" })).toHaveFocus();
      expect(preferences.get().usesPrevious).toBe(true);
      expect(ask).toHaveBeenCalledTimes(2);
    });

    it("offers no previous viewer where it would have nothing to show", async () => {
      answers(infoAbout(scan, { kind: "unsupported", decodable: false, lens: { supported: true, only: true } }));
      await lens();
      expect(screen.queryByRole("button", { name: "Use the previous viewer" })).not.toBeInTheDocument();
    });

    it("waits for the copy that the previous viewer needs, with the way back at hand", async () => {
      vi.useFakeTimers();
      const ask = answers(forLens, infoAbout(scan, isPreparing), infoAbout(scan, isPreparing), forBoth);
      await pass(0);
      press("Use the previous viewer");
      await pass(0);
      expect(panel()).toHaveTextContent("Preparing this file");
      expect(wayBack()).toHaveFocus();
      // Nobody has to wait for it.
      press("Use the new viewer");
      expect(screen.getByRole("region", { name: "Image viewer" })).toHaveTextContent("file_scan");
      await pass(60);
      expect(ask).toHaveBeenCalledTimes(2);
      press("Use the previous viewer");
      expect(panel()).toBeInTheDocument();
      await pass(1);
      expect(panel()).toBeInTheDocument();
      await pass(2);
      vi.useRealTimers();
      expect(await previousViewer()).toHaveAttribute("data-enhancement", "f");
      expect(ask).toHaveBeenLastCalledWith("file_scan", { copy: "awaited" });
      expect(ask).toHaveBeenCalledTimes(4);
    });

    it("does not wait for a copy that only Lens could show, if Lens shows the file itself", async () => {
      setPreferences({ usesPrevious: true });
      const ask = answers(infoAbout(scan, { ...isPreparing, preparing: "lens" }));
      expect(await lens()).toHaveTextContent("file_scan");
      expect(ask).toHaveBeenCalledTimes(1);
      expect(screen.queryByRole("button", { name: "Use the previous viewer" })).not.toBeInTheDocument();
    });

    it("waits until the copy is ready, and opens it", async () => {
      vi.useFakeTimers();
      const waiting = infoAbout(scan, { ...isPreparing, lens: { supported: false } });
      const ready = { ...forBoth, lens: { supported: false } };
      const ask = answers(waiting, waiting, new ApiError("away", 502, {}), new TypeError("offline"), ready);
      await pass(0);
      expect(panel()).toHaveTextContent("Preparing this file");
      expect(within(panel()!).getByRole("link", { name: "Download original" })).toHaveAttribute(
        "href",
        "/files/file_scan"
      );
      // The pauses grow, and a server that is away for a moment ends nothing.
      for (const [number, pause] of [1, 2, 4].entries()) {
        await pass(pause - 0.01);
        expect(ask).toHaveBeenCalledTimes(number + 1);
        await pass(0.01);
        expect(ask).toHaveBeenCalledTimes(number + 2);
        expect(ask).toHaveBeenLastCalledWith("file_scan", { copy: "awaited" });
        expect(panel()).toBeInTheDocument();
      }
      await pass(8);
      vi.useRealTimers();
      expect(await previousViewer()).toHaveAttribute("data-enhancement", "f");
      expect(panel()).not.toBeInTheDocument();
      expect(ask).toHaveBeenCalledTimes(5);
    });

    it("says so if the copy cannot be made, or if the file has gone", async () => {
      vi.useFakeTimers();
      const waiting = infoAbout(scan, { ...isPreparing, lens: { supported: false } });
      const message = "TIF files can't be previewed by the image engine yet.";
      const failed = infoAbout(scan, { kind: "unsupported", decodable: false, message, lens: { supported: false } });
      const ask = answers(waiting, failed);
      await pass(0);
      await pass(1);
      expect(screen.getByRole("region", { name: "File download" })).toHaveTextContent(message);
      await pass(60);
      expect(ask).toHaveBeenCalledTimes(2);

      cleanup();
      const asks = answers(waiting, new ApiError("gone", 404, { error: "file not found" }));
      await pass(0);
      await pass(1);
      expect(screen.getByRole("alert")).toHaveTextContent("This file couldn’t be opened");
      await pass(60);
      expect(asks).toHaveBeenCalledTimes(2);
    });

    it("goes on waiting if the server is busy", async () => {
      vi.useFakeTimers();
      const waiting = infoAbout(scan, { ...isPreparing, lens: { supported: false } });
      const ready = { ...forBoth, lens: { supported: false } };
      answers(waiting, new ApiError("slow", 408, {}), new ApiError("busy", 429, {}), ready);
      await pass(0);
      await pass(1);
      await pass(2);
      expect(panel()).toBeInTheDocument();
      await pass(4);
      vi.useRealTimers();
      expect(await previousViewer()).toBeInTheDocument();
    });

    it("says after ten minutes that it takes long, and lets somebody start again", async () => {
      vi.useFakeTimers();
      const waiting = infoAbout(scan, { ...isPreparing, lens: { supported: false } });
      const ask = vi.fn<ApiClient["getUploadViewer"]>(async () => waiting);
      workspace([scan], ask);
      await pass(0);
      const again = () => screen.queryByRole("button", { name: "Start again" });
      const wishes = () => ask.mock.calls.map(([, options]) => options?.copy);
      const wait = async (seconds: number) => {
        for (let past = 0; past < seconds; past += 5) await pass(5);
      };
      await wait(9 * 60);
      expect(again()).not.toBeInTheDocument();
      await wait(90);
      expect(panel()).toHaveTextContent("This is taking longer than usual.");
      // It may still come.
      const before = ask.mock.calls.length;
      await wait(15);
      expect(ask).toHaveBeenCalledTimes(before + 1);
      expect(wishes().filter((wish) => wish !== "awaited")).toEqual(["optional"]);

      // Whoever makes the copy may have given up. The server is asked for it once more, also if that
      // takes two attempts, and then only looked for.
      again()!.focus();
      press("Start again");
      expect(document.body).not.toHaveFocus();
      expect(again()).not.toBeInTheDocument();
      ask.mockClear();
      ask.mockRejectedValueOnce(new ApiError("away", 502, {}));
      await pass(1);
      await pass(2);
      await pass(4);
      expect(wishes()).toEqual([undefined, undefined, "awaited"]);
      expect(panel()).toHaveTextContent("Large files take a few minutes.");
    });

    it("gives the focus to the page if it was in what leaves", async () => {
      vi.useFakeTimers();
      const waiting = infoAbout(scan, { ...isPreparing, lens: { supported: false } });
      answers(waiting, new ApiError("gone", 404, {}), forBoth);
      const page = () => screen.getByRole("region", { name: "Scientific viewer workspace" });
      await pass(0);
      screen.getByRole("link", { name: "Download original" }).focus();
      await pass(1);
      expect(screen.getByRole("alert")).toBeInTheDocument();
      expect(page()).toHaveFocus();
      screen.getByRole("button", { name: "Try again" }).focus();
      press("Try again");
      expect(page()).toHaveFocus();
    });

    it.each(["Refuse", "Give up"])("does not wait for a copy that only Lens could show if it cannot: %s", async (reason) => {
      vi.useFakeTimers();
      const message = "OIB files can't be previewed by the image engine yet.";
      const ask = answers(infoAbout(scan, { ...isPreparing, preparing: "lens", message }));
      await pass(0);
      press(reason);
      // Without a GPU there is nobody for it. A copy may be all that Lens can show of a file.
      if (reason === "Refuse") {
        expect(panel()).toBeInTheDocument();
        return;
      }
      expect(screen.getByRole("region", { name: "File download" })).toHaveTextContent(message);
      await pass(60);
      expect(ask).toHaveBeenCalledTimes(1);
    });

    it.each<[string, UploadViewerInfo["lens"]]>([
      ["the previous viewer", { supported: false }],
      ["Lens", { supported: true, format: "converted" }],
    ])("goes on saying that a file is damaged when %s shows its copy", async (_who, lens) => {
      vi.useFakeTimers();
      answers(forLens, infoAbout(scan, isPreparing), { ...forBoth, lens });
      const words = "This file is damaged and may not be shown correctly.";
      await pass(0);
      press("Refuse as damaged");
      await pass(0);
      expect(panel()).toBeInTheDocument();
      expect(screen.getByText(words)).toBeInTheDocument();
      await pass(1);
      vi.useRealTimers();
      await (lens?.supported
        ? screen.findByRole("region", { name: "Image viewer" })
        : previousViewer());
      expect(panel()).not.toBeInTheDocument();
      expect(screen.getByText(words)).toBeInTheDocument();
    });

    it("does not ask while Lens shows the file, but once it has refused it, and then lets it try again", async () => {
      vi.useFakeTimers();
      const waiting = infoAbout(scan, { ...isPreparing, preparing: "lens" });
      const ask = answers(waiting, infoAbout(scan, { kind: "unsupported", decodable: false }));
      await pass(60);
      expect(screen.getByRole("region", { name: "Image viewer" })).toHaveTextContent("file_scan");
      expect(ask).toHaveBeenCalledTimes(1);
      press("Refuse");
      expect(panel()).toBeInTheDocument();
      await pass(1);
      expect(ask).toHaveBeenLastCalledWith("file_scan", { copy: "awaited" });
      // The server offers it again, because it can show the copy.
      expect(screen.getByRole("region", { name: "Image viewer" })).toHaveTextContent("file_scan");
    });

    it("does not ask while nobody sees it", async () => {
      vi.useFakeTimers();
      const ask = vi.fn(async () => infoAbout(scan, { ...isPreparing, lens: { supported: false } }));
      const url = (fileId: string) => `/files/${fileId}`;
      const client = { getUploadViewer: ask, resourceDownloadUrl: url } as unknown as ApiClient;
      const page = (active: boolean) => (
        <UploadViewerWorkspace uploadedFiles={[scan]} bisqueLinksByFileId={{}} apiClient={client} active={active} />
      );
      const { rerender } = render(page(true));
      await pass(0);
      rerender(page(false));
      await pass(60);
      expect(ask).toHaveBeenCalledTimes(1);
      rerender(page(true));
      await pass(1);
      expect(ask).toHaveBeenCalledTimes(2);
    });
  });

  it("gives way at once to a file of another kind", async () => {
    workspace([scan, pdfUpload], async () => infoAbout(scan));
    await lens();
    fireEvent.mouseDown(screen.getByRole("tab", { name: "bright-4b.pdf" }));
    expect(screen.queryByRole("region", { name: "Image viewer" })).not.toBeInTheDocument();
  });
});

describe("UploadViewerWorkspace volume defaults", () => {
  it("propagates scientific volume display defaults into the image viewer shell", async () => {
    const getUploadViewer = vi.fn(async (): Promise<UploadViewerInfo> => ({
      kind: "image",
      file_id: "file_ct",
      original_name: "ct-head.nii.gz",
      modality: "medical",
      backend_mode: "scalar",
      dims_order: "ZYX",
      axis_sizes: { T: 1, C: 1, Z: 32, Y: 512, X: 512 },
      selected_indices: { T: 0, C: 0, Z: 16 },
      is_volume: true,
      is_timeseries: false,
      is_multichannel: false,
      display_defaults: {
        enhancement: "hounsfield:350.000:1800.000",
        negative: false,
        rotate: 0,
        fusion_method: "a",
        channel_mode: "single",
        channels: [0],
        channel_colors: ["#ffffff"],
        time_index: 0,
        z_index: 16,
        scalar_colormap: "grayscale",
        volume_signal_floor: 0.12,
        volume_density: 1.75,
        volume_lighting: true,
        volume_lighting_strength: 0.72,
        volume_channel: 0,
        volume_view_preset: "iso",
        volume_camera_mode: "orthographic",
        volume_clip_min: { x: 0, y: 0, z: 0 },
        volume_clip_max: { x: 1, y: 1, z: 1 },
      },
      service_urls: {
        preview: "/v2/uploads/file_ct/preview",
        slice: "/v2/uploads/file_ct/slice",
        scalar_volume: "/v2/uploads/file_ct/scalar-volume",
      },
      metadata: {
        reader: "nifti-1",
        dims_order: "ZYX",
        array_shape: [32, 512, 512],
        array_dtype: "float32",
        array_min: -1024,
        array_max: 1823,
        physical_spacing: { z: 5, y: 0.439, x: 0.439 },
        scene_count: 1,
        header: {},
        filename_hints: {},
        warnings: [],
      },
      viewer: {
        status: "ready",
        warmup_mode: "lazy",
        backend_mode: "scalar",
        default_surface: "volume",
        available_surfaces: ["2d", "mpr", "volume", "metadata"],
        default_axis: "z",
        slice_axes: ["z", "y", "x"],
        channel_mode: "single",
        volume_mode: "scalar",
        render_policy: "scalar",
        delivery_mode: "scalar",
        diagnostic_surface: "mpr",
        first_paint_mode: "webgl",
        measurement_policy: "spacing-aware",
        texture_policy: "linear",
        display_capabilities: ["slice_navigation", "volume_context", "window_level"],
        viewer_capabilities: ["webgl_first_paint", "scalar_volume_delivery"],
        default_plane: {
          axis: "z",
          label: "XY plane",
          axes: ["Y", "X"],
          pixel_size: { width: 512, height: 512 },
          world_size: { width: 225, height: 225 },
          aspect_ratio: 1,
          spacing: { row: 0.439, col: 0.439 },
        },
        planes: {},
        tile_scheme: { tile_size: 256, format: "png", levels: [] },
        asset_preparation: {
          status: "ready",
          native_supported: true,
          tile_pyramid: "deferred",
          volume_representation: "scalar",
        },
      },
    }));
    const apiClient = {
      getUploadViewer,
      uploadDisplayUrl: vi.fn((fileId: string) => `/v2/uploads/${fileId}/display`),
    } as unknown as ApiClient;

    render(
      <UploadViewerWorkspace
        uploadedFiles={[
          {
            file_id: "file_ct",
            original_name: "ct-head.nii.gz",
            content_type: "application/gzip",
            size_bytes: 1024,
            sha256: "sha-ct",
            created_at: "2026-06-08T00:00:00Z",
          },
        ]}
        bisqueLinksByFileId={{}}
        apiClient={apiClient}
        active
      />
    );

    const shell = await screen.findByTestId("image-viewer-shell");
    expect(screen.getByRole("heading", { level: 1, name: "ct-head.nii.gz" })).toBeInTheDocument();
    expect(screen.getByText("Volume · 512 × 512 × 32 vox")).toBeInTheDocument();
    // Brain CT with only a heuristic backend window opens on the brain window.
    expect(shell).toHaveAttribute("data-enhancement", "hounsfield:40.000:80.000");
    expect(shell).toHaveAttribute("data-fusion", "a");
    expect(shell).toHaveAttribute("data-signal-floor", "0.12");
    expect(shell).toHaveAttribute("data-density", "1.75");
    expect(shell).toHaveAttribute("data-lighting", "true");
    expect(shell).toHaveAttribute("data-lighting-strength", "0.72");
    expect(shell).toHaveAttribute("data-view-preset", "iso");
    expect(shell).toHaveAttribute("data-camera-mode", "orthographic");
  });
});

describe("resolveDefaultEnhancement", () => {
  const make = (
    modality: string,
    metadata: Record<string, unknown>,
    enhancement?: string
  ): UploadViewerInfo =>
    ({
      modality,
      metadata,
      display_defaults: enhancement ? { enhancement } : {},
    }) as unknown as UploadViewerInfo;

  it("opens brain CT on the brain window, overriding a generic heuristic window", () => {
    expect(
      resolveDefaultEnhancement(
        make("medical", { array_min: -1024, array_max: 3071 }, "hounsfield:350.000:1800.000")
      )
    ).toBe("hounsfield:40.000:80.000");
  });

  it("leaves non-Hounsfield medical data (MRI starting near zero) on its source default", () => {
    expect(resolveDefaultEnhancement(make("medical", { array_min: 0, array_max: 1400 }, "d"))).toBe("d");
  });

  it("does not apply a brain window to non-medical modalities", () => {
    expect(
      resolveDefaultEnhancement(make("microscopy", { array_min: -1024, array_max: 3071 }, "d"))
    ).toBe("d");
  });

  it("respects a genuine DICOM acquisition window over the brain default", () => {
    expect(
      resolveDefaultEnhancement(
        make(
          "medical",
          { array_min: -1024, array_max: 3071, dicom: { wnd_center: 35, wnd_width: 75 } },
          "hounsfield:35.000:75.000"
        )
      )
    ).toBe("hounsfield:35.000:75.000");
  });
});

describe("normalizeSurface", () => {
  const medicalVolume = (defaultSurface = "2d") =>
    ({
      is_volume: true,
      viewer: { default_surface: defaultSurface, available_surfaces: ["2d", "metadata", "mpr", "volume"] },
    }) as unknown as UploadViewerInfo;

  it("defaults a NIfTI/DICOM volume to the 2D surface on first load (no current selection)", () => {
    expect(normalizeSurface(medicalVolume())).toBe("2d");
    expect(normalizeSurface(medicalVolume(), null)).toBe("2d");
  });

  it("forces 2D for a volume even if the backend default were mpr/volume", () => {
    expect(normalizeSurface(medicalVolume("volume"))).toBe("2d");
    expect(normalizeSurface(medicalVolume("mpr"))).toBe("2d");
  });

  it("preserves the surface the user explicitly switched to (does not force 2D back)", () => {
    expect(normalizeSurface(medicalVolume(), "volume")).toBe("volume");
    expect(normalizeSurface(medicalVolume(), "mpr")).toBe("mpr");
  });

  it("honors the backend default for a non-volume image", () => {
    const photo = {
      is_volume: false,
      viewer: { default_surface: "2d", available_surfaces: ["2d", "metadata"] },
    } as unknown as UploadViewerInfo;
    expect(normalizeSurface(photo)).toBe("2d");
  });

  it("falls back to 2D when surface info is missing", () => {
    expect(normalizeSurface(null)).toBe("2d");
  });
});
