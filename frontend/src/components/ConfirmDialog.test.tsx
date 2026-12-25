import { useState } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ConfirmDialog } from "./ConfirmDialog";

const ask = (props: Partial<Parameters<typeof ConfirmDialog>[0]> = {}) => {
  const onConfirm = vi.fn();
  const onClose = vi.fn();
  render(
    <ConfirmDialog
      open
      question="Delete this conversation?"
      confirmLabel="Delete"
      onConfirm={onConfirm}
      onClose={onClose}
      {...props}
    >
      Its messages are erased.
    </ConfirmDialog>
  );
  return { onConfirm, onClose };
};

describe("ConfirmDialog", () => {
  it("gives the focus back to the button it was asked from", async () => {
    function Harness() {
      const [open, setOpen] = useState(false);
      return (
        <>
          <button type="button" onClick={() => setOpen(true)}>
            Remove
          </button>
          <ConfirmDialog
            open={open}
            question="Remove it?"
            confirmLabel="Remove"
            onConfirm={vi.fn()}
            onClose={() => setOpen(false)}
          >
            It goes.
          </ConfirmDialog>
        </>
      );
    }
    render(<Harness />);
    const button = screen.getByRole("button", { name: "Remove" });
    button.focus();
    fireEvent.click(button);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(button).toHaveFocus());
  });

  it("asks, says what happens, and puts the way back first", () => {
    ask({ destructive: true });
    const dialog = screen.getByRole("alertdialog", { name: "Delete this conversation?" });
    expect(dialog).toHaveAccessibleDescription("Its messages are erased.");
    const [cancel, confirm] = screen.getAllByRole("button");
    expect(cancel).toHaveTextContent("Cancel");
    expect(cancel).toHaveAttribute("data-variant", "ghost");
    // Enter on a dialog that just opened must not delete anything.
    expect(cancel).toHaveFocus();
    expect(confirm).toHaveTextContent("Delete");
    expect(confirm).toHaveAttribute("data-variant", "destructive");
  });

  it("keeps red for what is gone afterwards", () => {
    ask({ question: "Move this file to trash?", confirmLabel: "Move to trash" });
    expect(screen.getByRole("button", { name: "Move to trash" })).toHaveAttribute(
      "data-variant",
      "default"
    );
  });

  it("confirms once, and then closes", () => {
    const first = ask();
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(first.onConfirm).toHaveBeenCalledOnce();
    expect(first.onClose).toHaveBeenCalledOnce();
    expect(first.onConfirm.mock.invocationCallOrder[0]).toBeLessThan(
      first.onClose.mock.invocationCallOrder[0]
    );
  });

  it("keeps its words while it fades out, when the caller has let go of what they were about", () => {
    const dialog = (name: string | null) => (
      <ConfirmDialog
        open={name !== null}
        question={name ? `Delete ${name}?` : "Delete this?"}
        confirmLabel="Delete"
        onConfirm={vi.fn()}
        onClose={vi.fn()}
      >
        {name ?? "This conversation"} is erased.
      </ConfirmDialog>
    );
    // The fade is the browser's. Without one the dialog would be gone at once, and there would be no words to read.
    const styleOf = window.getComputedStyle.bind(window);
    vi.spyOn(window, "getComputedStyle").mockImplementation((element) => {
      const state = element.getAttribute("data-state");
      return new Proxy(styleOf(element), {
        get: (style, key) =>
          key === "animationName" && state ? `fade-${state}` : Reflect.get(style, key, style),
      });
    });
    const { rerender } = render(dialog("Grain size"));
    rerender(dialog(null));
    const leaving = document.querySelector('[role="alertdialog"][data-state="closed"]');
    expect(leaving).toHaveTextContent("Delete Grain size?");
    expect(leaving).toHaveTextContent("Grain size is erased.");
    vi.restoreAllMocks();
  });

  it("closes on Escape without confirming, and does not confirm while it may not", () => {
    const { onConfirm, onClose } = ask({ confirmDisabled: true });
    expect(screen.getByRole("button", { name: "Delete" })).toBeDisabled();
    fireEvent.keyDown(screen.getByRole("alertdialog"), { key: "Escape" });
    expect(onClose).toHaveBeenCalledOnce();
    expect(onConfirm).not.toHaveBeenCalled();
  });
});
