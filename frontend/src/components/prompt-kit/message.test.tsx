import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { MessageAction, MessageActions } from "./message";

describe("MessageActions", () => {
  it("states whose row it is, whether it stays in sight and whether there is anything to act on yet", () => {
    const { container, rerender } = render(<MessageActions from="user">x</MessageActions>);
    const row = container.firstElementChild;
    expect(row).toHaveAttribute("data-role", "user");
    // Absent, not "false": the stylesheet matches on presence.
    expect(row).not.toHaveAttribute("data-pinned");
    expect(row).not.toHaveAttribute("data-waiting");
    rerender(
      <MessageActions from="assistant" pinned waiting>
        x
      </MessageActions>
    );
    expect(row).toHaveAttribute("data-role", "assistant");
    expect(row).toHaveAttribute("data-pinned", "true");
    expect(row).toHaveAttribute("data-waiting", "true");
  });

  it("names every icon for a screen reader, and passes the click on", () => {
    const onClick = vi.fn();
    render(
      <MessageAction label="Copy message" tip="Copy" onClick={onClick}>
        <svg aria-hidden="true" />
      </MessageAction>
    );
    const button = screen.getByRole("button", { name: "Copy message" });
    expect(button).toHaveAttribute("type", "button");
    expect(button).not.toHaveAttribute("title");
    button.click();
    expect(onClick).toHaveBeenCalledOnce();
  });
});
