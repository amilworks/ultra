import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { UploadFlightChip } from "./UploadFlightChip";

describe("UploadFlightChip", () => {
  it("is there only while something is uploading", () => {
    const { container, rerender } = render(<UploadFlightChip inFlightCount={0} onOpen={vi.fn()} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<UploadFlightChip inFlightCount={1} onOpen={vi.fn()} />);
    expect(screen.getByRole("button")).toHaveTextContent(/^Uploading 1 file…$/);
    rerender(<UploadFlightChip inFlightCount={1_200} onOpen={vi.fn()} />);
    expect(screen.getByRole("button")).toHaveTextContent(/^Uploading 1,200 files…$/);
  });

  it("says where it goes and takes you there", () => {
    const onOpen = vi.fn();
    render(<UploadFlightChip inFlightCount={2} onOpen={onOpen} />);
    fireEvent.click(screen.getByRole("button", { name: "Uploading 2 files. Open Resources." }));
    expect(onOpen).toHaveBeenCalledOnce();
  });

  it("stands still: the words say it is under way", () => {
    const { container } = render(<UploadFlightChip inFlightCount={2} onOpen={vi.fn()} />);
    expect(container.innerHTML).not.toMatch(/animate-|<svg/);
  });
});
