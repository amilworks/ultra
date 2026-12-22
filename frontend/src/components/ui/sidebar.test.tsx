import * as React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  Sidebar,
  SidebarContent,
  SidebarProvider,
  SidebarTrigger,
} from "./sidebar";

const setViewportWidth = (width: number): void => {
  Object.defineProperty(window, "innerWidth", {
    value: width,
    writable: true,
    configurable: true,
  });
  vi.stubGlobal(
    "matchMedia",
    vi.fn((query: string) => {
      const breakpoint = Number(query.match(/max-width:\s*(\d+)px/)?.[1] ?? width);
      return {
        matches: width <= breakpoint,
        media: query,
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      };
    })
  );
};

function MobileSidebarActionHarness() {
  const [panel, setPanel] = React.useState("chat");

  return (
    <SidebarProvider>
      <Sidebar>
        <SidebarContent>
          <button
            type="button"
            data-sidebar-close-mobile="true"
            onClick={() => setPanel("resources")}
          >
            Resources
          </button>
          <input aria-label="Rename chat" />
        </SidebarContent>
      </Sidebar>
      <main>
        <SidebarTrigger aria-label="Open navigation" />
        <p>Panel: {panel}</p>
      </main>
    </SidebarProvider>
  );
}

describe("Sidebar", () => {
  beforeEach(() => {
    setViewportWidth(430);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("lets mobile close actions run before dismissing the sheet", async () => {
    render(<MobileSidebarActionHarness />);

    fireEvent.click(screen.getByRole("button", { name: "Open navigation" }));
    fireEvent.click(await screen.findByRole("button", { name: "Resources" }));

    expect(screen.getByText("Panel: resources")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: "Resources" })).not.toBeInTheDocument();
    });
  });

  it("closes the drawer on Escape and gives the focus back to the button that opened it", async () => {
    render(<MobileSidebarActionHarness />);
    const trigger = screen.getByRole("button", { name: "Open navigation" });
    trigger.focus();
    fireEvent.click(trigger);

    fireEvent.keyDown(await screen.findByRole("button", { name: "Resources" }), { key: "Escape" });

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(trigger).toHaveFocus());
  });

  it("keeps the drawer open when Escape only leaves a field in it", async () => {
    render(<MobileSidebarActionHarness />);
    fireEvent.click(screen.getByRole("button", { name: "Open navigation" }));

    fireEvent.keyDown(await screen.findByRole("textbox", { name: "Rename chat" }), { key: "Escape" });

    expect(screen.getByRole("dialog", { name: "Navigation" })).toBeInTheDocument();
  });

  it("does not bring the drawer back when a window that was made wide is narrow again", async () => {
    const width = (value: number) => {
      setViewportWidth(value);
      act(() => listeners.forEach((listener) => listener()));
    };
    const listeners = new Set<() => void>();
    vi.stubGlobal("matchMedia", () => ({
      addEventListener: (_type: string, listener: () => void) => listeners.add(listener),
      removeEventListener: (_type: string, listener: () => void) => listeners.delete(listener),
    }));
    render(<MobileSidebarActionHarness />);
    fireEvent.click(screen.getByRole("button", { name: "Open navigation" }));
    expect(await screen.findByRole("dialog", { name: "Navigation" })).toBeInTheDocument();
    width(1280);
    width(430);
    expect(screen.queryByRole("dialog", { name: "Navigation" })).not.toBeInTheDocument();
  });
});

describe("folding the sidebar", () => {
  beforeEach(() => {
    setViewportWidth(1280);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  const draw = (extra?: React.ReactNode) => {
    render(
      <SidebarProvider>
        <Sidebar collapsible="icon">
          <SidebarTrigger when="collapsed" aria-label="Expand sidebar" />
          <SidebarContent>
            <SidebarTrigger when="expanded" aria-label="Collapse sidebar" />
          </SidebarContent>
        </Sidebar>
        <main>
          <div contentEditable suppressContentEditableWarning className="composer-editor" data-testid="composer" />
          <div contentEditable suppressContentEditableWarning data-testid="note" />
          <textarea aria-label="Description" />
          <input aria-label="Search" />
          {extra}
        </main>
      </SidebarProvider>
    );
    const state = () => document.querySelector("[data-slot=sidebar][data-state]")?.getAttribute("data-state");
    const fold = (from: Element) => fireEvent.keyDown(from, { key: "b", metaKey: true });
    return { state, fold };
  };

  it("hands the keyboard to the button that undoes it, both ways", () => {
    const { state } = draw();
    const collapse = screen.getByRole("button", { name: "Collapse sidebar" });
    const expand = screen.getByRole("button", { name: "Expand sidebar" });
    collapse.focus();
    fireEvent.click(collapse);
    expect(state()).toBe("collapsed");
    expect(expand).toHaveFocus();
    fireEvent.click(expand);
    expect(state()).toBe("expanded");
    expect(collapse).toHaveFocus();
  });

  it("leaves the focus where it is when it was not in the sidebar", () => {
    const { state, fold } = draw();
    const search = screen.getByRole("textbox", { name: "Search" });
    search.focus();
    fold(search);
    expect(state()).toBe("collapsed");
    expect(search).toHaveFocus();
  });

  it("works from the composer, also when its editor has taken the key", () => {
    const { state, fold } = draw();
    const composer = screen.getByTestId("composer");
    // ProseMirror prevents the browser's bold for these keys, whether or not it has a bold of its own.
    composer.addEventListener("keydown", (event) => event.preventDefault());
    fold(composer);
    expect(state()).toBe("collapsed");
  });

  it("leaves the keys to a note and to a longer text, where they make a word bold", () => {
    const { state, fold } = draw();
    expect(fold(screen.getByTestId("note"))).toBe(true);
    expect(fold(screen.getByRole("textbox", { name: "Description" }))).toBe(true);
    expect(state()).toBe("expanded");
  });

  it("does nothing behind an open dialog", () => {
    const { state, fold } = draw(<div role="dialog" aria-label="Settings" data-state="open" />);
    fold(document.body);
    expect(state()).toBe("expanded");
  });
});

describe("what a row holds", () => {
  it("is asked of the row's neighbour, never of the item around both", () => {
    // With one `group-has-…` rule in the sheet Chrome styles the whole page again whenever a menu, a tooltip or
    // a dialog enters or leaves the body: 1500 elements on a desktop.
    const sources = import.meta.glob<string>("/src/**/*.{ts,tsx}", {
      query: "?raw",
      import: "default",
      eager: true,
    });
    const asking = Object.entries(sources).filter(([, source]) => /(?:group|peer)-has-(?:\[|[a-z])/.test(source));
    expect(Object.keys(sources).length).toBeGreaterThan(200);
    expect(asking.map(([file]) => file)).toEqual([]);
  });
});
