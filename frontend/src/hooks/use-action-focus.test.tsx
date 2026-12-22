import { useRef, useState } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { useActionFocus } from "./use-action-focus";

/** A browser takes the focus from a button that goes off. jsdom leaves it there, so this does it. */
const loseFocus = (): void => {
  const elsewhere = document.body.appendChild(document.createElement("button"));
  elsewhere.focus();
  elsewhere.remove();
  expect(document.body).toHaveFocus();
};

function Screen({ leaves = false }: { leaves?: boolean }) {
  const [state, setState] = useState<"idle" | "busy" | "over">("idle");
  const placeRef = useRef<HTMLDivElement>(null);
  const startedBy = useActionFocus(state === "busy", () => placeRef.current);
  const startedByItself = () => {
    startedBy();
    setState("over");
  };
  return (
    <div ref={placeRef} tabIndex={-1} data-testid="place">
      {leaves && state === "over" ? null : (
        <button
          type="button"
          disabled={state === "busy"}
          onClick={() => {
            startedBy();
            setState("busy");
          }}
        >
          Save
        </button>
      )}
      <input aria-label="Search" />
      <button type="button" onClick={() => setState("over")}>
        Answer
      </button>
      <button type="button" onClick={startedByItself}>
        Next image
      </button>
    </div>
  );
}

const start = (): HTMLElement => {
  const save = screen.getByRole("button", { name: "Save" });
  save.focus();
  fireEvent.click(save);
  loseFocus();
  return save;
};
const answer = () => fireEvent.click(screen.getByRole("button", { name: "Answer" }));

describe("useActionFocus", () => {
  it("gives the focus back to the button once the action is over", () => {
    render(<Screen />);
    const save = start();
    answer();
    expect(save).toHaveFocus();
  });

  it("goes to the place named instead when the button has left", () => {
    render(<Screen leaves />);
    start();
    answer();
    expect(screen.getByTestId("place")).toHaveFocus();
  });

  it("leaves the focus alone when someone has moved it by then", () => {
    render(<Screen />);
    start();
    const search = screen.getByRole("textbox", { name: "Search" });
    search.focus();
    answer();
    expect(search).toHaveFocus();
  });

  it("doesn't go back to a button that was never off once someone has left it", () => {
    const { rerender } = render(<Screen />);
    const next = screen.getByRole("button", { name: "Next image" });
    next.focus();
    fireEvent.click(next);
    expect(next).toHaveFocus();
    next.blur();
    rerender(<Screen />);
    expect(document.body).toHaveFocus();
  });

  it("counts a dialog that took the focus from its own button as nothing", () => {
    render(
      <div role="dialog" tabIndex={-1} aria-label="Add a user">
        <Screen />
      </div>
    );
    const save = start();
    screen.getByRole("dialog").focus();
    answer();
    expect(save).toHaveFocus();
  });
});
