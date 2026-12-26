import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ComposerAttachment, ComposerAttachmentGroup } from "./ComposerAttachment";

describe("composer attachments", () => {
  it("names a file, keeps the end of a long name, and takes it off with one named cross", () => {
    const onRemove = vi.fn();
    const name = "a-long-name-for-a-plate-measured-on-2026-12-20.csv";
    render(
      <ComposerAttachmentGroup label="Files for this message">
        <ComposerAttachment name={name} detail="8 B" onRemove={onRemove} />
      </ComposerAttachmentGroup>
    );
    const group = screen.getByRole("group", { name: "Files for this message" });
    expect(group.textContent).toBe(`${name}8 B`);
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: `Remove ${name}` }));
    expect(onRemove).toHaveBeenCalledTimes(1);
  });

  it("shows the first picture that the browser can show, and its icon if there is none", () => {
    const { container, rerender } = render(<ComposerAttachment name="cells.tif" pictures={["/a", "/b"]} />);
    const picture = () => container.querySelector("img");
    expect(picture()).toHaveAttribute("src", "/a");
    expect(container.querySelector("svg")).toBeNull();
    fireEvent.error(picture()!);
    expect(picture()).toHaveAttribute("src", "/b");
    fireEvent.error(picture()!);
    expect(picture()).toBeNull();
    expect(container.querySelector("svg")).toBeInTheDocument();
    // Another file in the same place has its own.
    rerender(<ComposerAttachment name="other.tif" pictures={["/c"]} />);
    expect(picture()).toHaveAttribute("src", "/c");
    rerender(<ComposerAttachment name="table.csv" />);
    expect(picture()).toBeNull();
  });

  it("shows how much of the files has been sent, and offers no cross meanwhile", () => {
    render(
      <ComposerAttachmentGroup label="Files for this message" uploadPercent={30}>
        <ComposerAttachment name="a.csv" />
      </ComposerAttachmentGroup>
    );
    const progress = screen.getByRole("progressbar", { name: "Uploading" });
    expect(progress).toHaveAttribute("aria-valuenow", "30");
    expect(screen.getByText("30%")).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("says what will become of files, once, and leaves that to the progress while they go", () => {
    const group = (uploadPercent?: number) => (
      <ComposerAttachmentGroup label="Ready to upload" labelShown uploadPercent={uploadPercent}>
        <ComposerAttachment name="a.csv" />
      </ComposerAttachmentGroup>
    );
    const { rerender } = render(group());
    // The group already has this name, so a screen reader does not hear it twice.
    expect(screen.getByText("Ready to upload")).toHaveAttribute("aria-hidden", "true");
    expect(screen.getByRole("group", { name: "Ready to upload" })).toBeInTheDocument();
    rerender(group(10));
    expect(screen.queryByText("Ready to upload")).not.toBeInTheDocument();
  });

  it("runs the one action for all of them", () => {
    const onClick = vi.fn();
    render(
      <ComposerAttachmentGroup label="Files" action={{ label: "Clear", onClick }}>
        <ComposerAttachment name="a.csv" />
        <ComposerAttachment name="b.csv" />
      </ComposerAttachmentGroup>
    );
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(onClick).toHaveBeenCalledTimes(1);
  });
});
