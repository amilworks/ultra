import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ResourceMentionPicker } from "./ResourceMentionPicker";
import { resourceMentionKindLabel, resourceMentionOptionId } from "@/features/chat/resource-mention";
import type { ResourceRecord } from "@/types";

const resource = (overrides: Partial<ResourceRecord>): ResourceRecord =>
  ({
    file_id: "f1",
    original_name: "fused.ply",
    content_type: "application/octet-stream",
    size_bytes: 226_000_000,
    created_at: "2026-08-20T00:25:00Z",
    resource_kind: "file",
    source_type: "upload",
    ...overrides,
  }) as ResourceRecord;

const baseProps = {
  variant: "popover" as const,
  anchor: { left: 40 },
  listboxId: "mention-list",
  query: "fus",
  loading: false,
  activeFileId: "f1",
  onActivate: vi.fn(),
  onPick: vi.fn(),
};

describe("ResourceMentionPicker", () => {
  it("lists results as a listbox with the active row selected and the match emphasized", () => {
    const results = [resource({}), resource({ file_id: "f2", original_name: "fused_model1.ply" })];
    const { container } = render(<ResourceMentionPicker {...baseProps} results={results} />);
    const options = screen.getAllByRole("option");
    expect(options).toHaveLength(2);
    expect(options[0].getAttribute("aria-selected")).toBe("true");
    expect(options[0].id).toBe(resourceMentionOptionId("mention-list", "f1"));
    expect(container.querySelector(".composer-mention-match")?.textContent).toBe("fus");
    // The name already says what kind of file it is; the row adds its size and its day.
    expect(container.querySelector(".composer-menu-detail")?.textContent).toMatch(/^216 MB · Aug \d+$/);
    // Anchored at the caret on desktop.
    const picker = container.querySelector(".composer-mention-picker") as HTMLElement;
    expect(picker.style.left).toBe("40px");
  });

  it("reports hover and pointer picks, and never steals focus on mousedown", () => {
    const onActivate = vi.fn();
    const onPick = vi.fn();
    const results = [resource({})];
    render(
      <ResourceMentionPicker
        {...baseProps}
        activeFileId={null}
        results={results}
        onActivate={onActivate}
        onPick={onPick}
      />
    );
    const option = screen.getByRole("option");
    // A list that changes under a still pointer fires mouseenter. That is not a choice.
    fireEvent.mouseEnter(option);
    fireEvent.mouseOver(option);
    expect(onActivate).not.toHaveBeenCalled();
    fireEvent.mouseMove(option);
    expect(onActivate).toHaveBeenCalledTimes(1);
    expect(onActivate).toHaveBeenCalledWith("f1");
    const mouseDown = fireEvent.mouseDown(option);
    // mousedown was cancelled: the textarea keeps focus and its caret.
    expect(mouseDown).toBe(false);
    fireEvent.click(option);
    expect(onPick).toHaveBeenCalledWith(results[0]);
  });

  it("bolds a match on both sides of the cut in a long name", () => {
    const name = "fused_field_07_tile_18_channel_2.ply";
    const { container } = render(
      <ResourceMentionPicker
        {...baseProps}
        query="channel_2"
        results={[resource({ original_name: name })]}
      />
    );
    const title = container.querySelector(".composer-menu-title")!;
    expect(title.textContent).toBe(name);
    const bold = [...title.querySelectorAll(".composer-mention-match")].map((node) => node.textContent);
    expect(bold.join("")).toBe("channel_2");
    expect(bold.length).toBe(2);
  });

  it("shows the address when that is what matched, and the kind when the name has no extension", () => {
    const { container, rerender } = render(
      <ResourceMentionPicker
        {...baseProps}
        query="00-abc"
        results={[resource({ source_uri: "https://bisque.example/00-abc" })]}
      />
    );
    const detail = () => container.querySelector(".composer-menu-detail")?.textContent;
    expect(detail()).toBe("https://bisque.example/00-abc");
    rerender(
      <ResourceMentionPicker
        {...baseProps}
        query=""
        results={[resource({ original_name: "plate 7", resource_kind: "dataset" })]}
      />
    );
    expect(detail()).toMatch(/^Dataset · 216 MB · Aug \d+$/);
  });

  it("explains an empty list in the right voice for each cause", () => {
    vi.useFakeTimers();
    const { rerender } = render(
      <ResourceMentionPicker {...baseProps} results={[]} loading />
    );
    // Shapes at once. The words show only when the wait is long enough to wonder about.
    expect(screen.getByText("Searching your library…")).toHaveClass("sr-only");
    act(() => vi.advanceTimersByTime(2_000));
    expect(screen.getByText("Searching your library…")).not.toHaveClass("sr-only");
    vi.useRealTimers();
    rerender(<ResourceMentionPicker {...baseProps} results={[]} loading={false} />);
    expect(screen.getByText("Nothing in your library matches “fus”.")).toBeInTheDocument();
    rerender(<ResourceMentionPicker {...baseProps} results={[]} loading={false} query="" />);
    expect(screen.getByText("Your library is empty.")).toBeInTheDocument();
    rerender(
      <ResourceMentionPicker {...baseProps} results={[]} loading={false} error="boom" />
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Your library could not be searched.");
    // Enter does nothing here, so nothing says that it does.
    expect(screen.queryByText(/bring in/)).not.toBeInTheDocument();
  });

  it("offers the upload fallback in the footer when given one", () => {
    const onUploadInstead = vi.fn();
    render(
      <ResourceMentionPicker {...baseProps} results={[]} onUploadInstead={onUploadInstead} />
    );
    fireEvent.click(screen.getByText("Upload instead…"));
    expect(onUploadInstead).toHaveBeenCalledTimes(1);
  });

  it("derives a short mono kind label from the extension, else the kind", () => {
    expect(resourceMentionKindLabel(resource({ original_name: "3percentEBSD.h5" }))).toBe("H5");
    expect(resourceMentionKindLabel(resource({ original_name: "a.ome.zarr" }))).toBe("ZARR");
    expect(
      resourceMentionKindLabel(resource({ original_name: "noext", resource_kind: "image" }))
    ).toBe("IMAGE");
    expect(
      resourceMentionKindLabel(resource({ original_name: "x.verylongext", resource_kind: "table" }))
    ).toBe("TABLE");
  });
});
