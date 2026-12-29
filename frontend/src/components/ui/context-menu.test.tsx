import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ComponentProps } from "react";
import { describe, expect, it, vi } from "vitest";

import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from "./context-menu";

function Menu({ children = "Resource", ...props }: ComponentProps<typeof ContextMenuTrigger>) {
  return (
    <ContextMenu>
      <ContextMenuTrigger tabIndex={0} {...props}>{children}</ContextMenuTrigger>
      <ContextMenuContent><ContextMenuItem>View</ContextMenuItem></ContextMenuContent>
    </ContextMenu>
  );
}

describe("ContextMenu keyboard opening", () => {
  it("opens at the focused trigger with Shift+F10 and returns focus on Escape", async () => {
    const onContextMenu = vi.fn();
    render(<Menu onContextMenu={onContextMenu} />);
    const trigger = screen.getByText("Resource");
    vi.spyOn(trigger, "getBoundingClientRect").mockReturnValue(new DOMRect(80, 120, 200, 90));
    trigger.focus();
    expect(fireEvent.keyDown(trigger, { key: "F10", shiftKey: true })).toBe(false);
    expect(onContextMenu).toHaveBeenCalledTimes(1);
    expect(onContextMenu.mock.calls[0][0]).toMatchObject({ clientX: 88, clientY: 128 });
    const item = await screen.findByRole("menuitem", { name: "View" });
    await waitFor(() => expect(item).toHaveFocus());
    fireEvent.keyDown(item, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("menu")).not.toBeInTheDocument());
    await waitFor(() => expect(trigger).toHaveFocus());
  });

  it.each(["disabled", "caller", "child"])("respects %s cancellation", (source) => {
    const cancel = vi.fn((event) => event.preventDefault());
    render(source === "child"
      ? <Menu asChild><button onKeyDown={cancel}>Resource</button></Menu>
      : <Menu disabled={source === "disabled"} onKeyDown={source === "caller" ? cancel : undefined} />);
    fireEvent.keyDown(screen.getByText("Resource"), { key: "F10", shiftKey: true });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    if (source !== "disabled") expect(cancel).toHaveBeenCalledOnce();
  });

  it("preserves a descendant control's keyboard context menu", () => {
    const onContextMenu = vi.fn();
    render(<Menu onContextMenu={onContextMenu}><input aria-label="Rename" /></Menu>);
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "F10", shiftKey: true });
    expect(onContextMenu).not.toHaveBeenCalled();
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });

  it.each([
    { key: "F10" },
    { key: "F10", shiftKey: true, altKey: true },
    { key: "F10", shiftKey: true, ctrlKey: true },
    { key: "F10", shiftKey: true, metaKey: true },
    { key: "F10", shiftKey: true, isComposing: true },
  ])("leaves unrelated or composing keystrokes alone: %j", (key) => {
    render(<Menu />);
    expect(fireEvent.keyDown(screen.getByText("Resource"), key)).toBe(true);
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });
});

describe("ContextMenu under a pointer", () => {
  /** The page of a test has no width, so the menu stands at the left of the place. */
  const placeOf = (menu: HTMLElement) =>
    menu.closest<HTMLElement>("[data-radix-popper-content-wrapper]")?.style.transform;

  it("opens where it is asked for, also while it is still open elsewhere", async () => {
    render(<Menu />);
    const trigger = screen.getByText("Resource");
    fireEvent.contextMenu(trigger, { clientX: 100, clientY: 200 });
    await waitFor(() => expect(placeOf(screen.getByRole("menu"))).toBe("translate(98px, 200px)"));
    fireEvent.contextMenu(trigger, { clientX: 300, clientY: 50 });
    await waitFor(() => expect(placeOf(screen.getByRole("menu"))).toBe("translate(298px, 50px)"));
  });

  it("chooses nothing when the finger that has opened it is lifted", async () => {
    render(<Menu />);
    const trigger = screen.getByText("Resource");
    expect(fireEvent.touchEnd(trigger)).toBe(true);
    fireEvent.contextMenu(trigger);
    await screen.findByRole("menu");
    expect(fireEvent.touchEnd(trigger)).toBe(false);
  });

  it("takes back what would lie outside a narrow window", async () => {
    render(<Menu />);
    fireEvent.contextMenu(screen.getByText("Resource"));
    const beyond = "[max(0px,100%-var(--room))]";
    expect(await screen.findByRole("menu")).toHaveClass(
      `pointer-coarse:data-[side=left]:left-${beyond}`,
      `pointer-coarse:data-[side=right]:right-${beyond}`,
      "relative",
      "[--room:var(--radix-context-menu-content-available-width)]"
    );
  });
});
