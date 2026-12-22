import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeAll, describe, expect, it, vi } from "vitest";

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

import type { ApiClient } from "@/lib/api";
import type { ResourceCsvRows, ResourceTextHead, UploadedFileRecord } from "@/types";

import { TextResourceViewer } from "./TextResourceViewer";

function file(overrides: Partial<UploadedFileRecord>): UploadedFileRecord {
  return {
    file_id: "f1",
    original_name: "data.csv",
    content_type: "text/csv",
    size_bytes: 2048,
    sha256: "abc",
    created_at: "2026-06-22T00:00:00Z",
    ...overrides,
  } as UploadedFileRecord;
}

function fakeClient(overrides: Partial<ApiClient>): ApiClient {
  return {
    resourceDownloadUrl: (id: string) => `/v2/resources/${id}/download`,
    ...overrides,
  } as unknown as ApiClient;
}

describe("TextResourceViewer", () => {
  it("renders a CSV as a table with header, rows, and footer", async () => {
    const csv: ResourceCsvRows = {
      file_id: "f1",
      original_name: "data.csv",
      delimiter: ",",
      columns: ["id", "name", "score"],
      rows: [
        ["1", "alpha", "10"],
        ["2", "beta", "20"],
      ],
      offset_bytes: 0,
      next_offset_bytes: 40,
      returned_rows: 2,
      has_more: false,
      approx_total_rows: 2,
      total_size_bytes: 2048,
    };
    const apiClient = fakeClient({ resourceCsvRows: vi.fn().mockResolvedValue(csv) });

    render(<TextResourceViewer file={file({})} kind="csv" apiClient={apiClient} />);

    expect(await screen.findByText("alpha")).toBeInTheDocument();
    // The screen's header names the file and its kind; the viewer does not say them again.
    expect(screen.queryByText("data.csv")).not.toBeInTheDocument();
    expect(screen.getByText("beta")).toBeInTheDocument();
    // Column header present.
    expect(screen.getByRole("columnheader", { name: "name" })).toBeInTheDocument();
    // Footer summarizes the table.
    expect(screen.getByText(/3 columns/)).toBeInTheDocument();
  });

  it("renders JSON pretty-printed and converts to YAML via the toggle", async () => {
    const head: ResourceTextHead = {
      file_id: "f1",
      original_name: "config.json",
      content_type: "application/json",
      format: "json",
      total_size_bytes: 40,
      offset: 0,
      returned_bytes: 40,
      next_offset: 40,
      truncated: false,
      encoding: "utf-8",
      eol: "lf",
      line_count: 1,
      approx_total_lines: 1,
      text: '{"model":"deepseek_v4","enabled":true}',
    };
    const apiClient = fakeClient({ resourceTextHead: vi.fn().mockResolvedValue(head) });

    render(<TextResourceViewer file={file({ original_name: "config.json", content_type: "application/json" })} kind="json" apiClient={apiClient} />);

    // Pretty-printed JSON shows the key on its own line.
    await waitFor(() => expect(screen.getByText(/"model"/)).toBeInTheDocument());

    // Toggle to YAML (Radix renders single-mode items as radios; the YAML
    // highlighter splits a "key:" across spans, so assert on the surface text).
    fireEvent.click(screen.getByText("YAML"));
    await waitFor(() => {
      const surface = document.querySelector(".text-viewer-surface");
      expect(surface?.textContent ?? "").toContain("model: deepseek_v4");
    });
  });

  it("caps the wrapped <pre> so enabling wrap on a large head cannot freeze the main thread", async () => {
    const bigText = "x".repeat(250_000); // > WRAP_CHAR_CAP (200k)
    const head: ResourceTextHead = {
      file_id: "f1",
      original_name: "big.txt",
      content_type: "text/plain",
      format: "text",
      total_size_bytes: 250_000,
      offset: 0,
      returned_bytes: 250_000,
      next_offset: 250_000,
      truncated: false,
      encoding: "utf-8",
      eol: "lf",
      line_count: 1,
      approx_total_lines: 1,
      text: bigText,
    };
    const apiClient = fakeClient({ resourceTextHead: vi.fn().mockResolvedValue(head) });
    render(<TextResourceViewer file={file({ original_name: "big.txt", content_type: "text/plain" })} kind="text" apiClient={apiClient} />);

    const wrap = await screen.findByRole("button", { name: "Wrap lines" });
    expect(wrap).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(wrap);
    expect(wrap).toHaveAttribute("aria-pressed", "true");
    await waitFor(() => expect(screen.getByText(/Wrapped preview limited/)).toBeInTheDocument());
    // Only the capped slice is in the DOM, not the full 250k characters.
    const pre = document.querySelector(".text-viewer-pre-wrap");
    expect((pre?.textContent ?? "").length).toBeLessThanOrEqual(200_000);
  });

  it("shows a calm large-file banner when the head is truncated", async () => {
    const head: ResourceTextHead = {
      file_id: "f1",
      original_name: "huge.log",
      content_type: "text/plain",
      format: "text",
      total_size_bytes: 5_000_000,
      offset: 0,
      returned_bytes: 2_000_000,
      next_offset: 2_000_000,
      truncated: true,
      encoding: "utf-8",
      eol: "lf",
      line_count: 1200,
      approx_total_lines: 3000,
      text: "line a\nline b\nline c\n",
    };
    const apiClient = fakeClient({ resourceTextHead: vi.fn().mockResolvedValue(head) });

    render(<TextResourceViewer file={file({ original_name: "huge.log", content_type: "text/plain" })} kind="text" apiClient={apiClient} />);

    expect(await screen.findByText(/Large file/)).toBeInTheDocument();
    expect(screen.getByText(/Download for the full file/)).toBeInTheDocument();
  });

  it("still says that a file is cut short when it cannot be converted for that reason", async () => {
    const head: ResourceTextHead = {
      file_id: "f1",
      original_name: "runs.json",
      content_type: "application/json",
      format: "json",
      total_size_bytes: 9_000_000,
      offset: 0,
      returned_bytes: 2_000_000,
      next_offset: 2_000_000,
      truncated: true,
      encoding: "utf-8",
      eol: "lf",
      line_count: 24_893,
      approx_total_lines: 90_005,
      text: '{"runs":[{"id":1},',
    };
    const apiClient = fakeClient({ resourceTextHead: vi.fn().mockResolvedValue(head) });
    const { container } = render(
      <TextResourceViewer file={file({ original_name: "runs.json", content_type: "application/json" })} kind="json" apiClient={apiClient} />
    );
    const notice = () => container.querySelector("[data-slot='notice']")?.textContent;
    await waitFor(() =>
      expect(notice()).toBe(
        "Large file: showing the first 24,893 lines of about 90,005. Download for the full file."
      )
    );
    fireEvent.click(screen.getByText("YAML"));
    await waitFor(() =>
      expect(notice()).toBe(
        "Large file: showing the first 24,893 lines of about 90,005, as they are: only a whole document can be converted. Download for the full file."
      )
    );
  });

  it("says when a file cannot be read, and reads it again on demand", async () => {
    const head: ResourceTextHead = {
      file_id: "f1",
      original_name: "notes.txt",
      content_type: "text/plain",
      format: "text",
      total_size_bytes: 12,
      offset: 0,
      returned_bytes: 12,
      next_offset: 12,
      truncated: false,
      encoding: "utf-8",
      eol: "lf",
      line_count: 1,
      approx_total_lines: 1,
      text: "second time\n",
    };
    const resourceTextHead = vi.fn().mockRejectedValueOnce(new Error("read: 502")).mockResolvedValue(head);
    render(
      <TextResourceViewer
        file={file({ original_name: "notes.txt", content_type: "text/plain" })}
        kind="text"
        apiClient={fakeClient({ resourceTextHead })}
      />
    );

    const problem = await screen.findByRole("alert");
    expect(problem).not.toHaveTextContent("read: 502");
    fireEvent.click(within(problem).getByRole("button", { name: "Details" }));
    expect(problem).toHaveTextContent("read: 502");
    fireEvent.click(within(problem).getByRole("button", { name: "Try again" }));
    expect(await screen.findByText(/second time/)).toBeInTheDocument();
    expect(resourceTextHead).toHaveBeenCalledTimes(2);
  });
});
