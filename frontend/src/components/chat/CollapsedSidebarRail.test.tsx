import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SidebarProvider } from "@/components/ui/sidebar";
import type { HistoryItem } from "@/features/chat/history";
import { CollapsedSidebarRail } from "./CollapsedSidebarRail";
import { SidebarPlaces, type SidebarPlace } from "./SidebarNav";

const places: SidebarPlace[] = [
  { id: "new-chat", label: "New chat", icon: <svg aria-hidden />, shortcutKey: "o", onSelect: vi.fn() },
  { id: "resources", label: "Resources", icon: <svg aria-hidden />, active: true, onSelect: vi.fn() },
  { id: "notes", label: "Notes", icon: <svg aria-hidden />, onSelect: vi.fn() },
];
const bisquePlaces: SidebarPlace[] = [
  { id: "bisque", label: "Go to BisQue", icon: <svg aria-hidden />, href: "https://bisque.example.org" },
];
const chat = (id: string, title: string): HistoryItem => ({
  id,
  title,
  preview: "",
  period: "Today",
  running: false,
  messageCount: 2,
});

const renderRail = (props: Partial<Parameters<typeof CollapsedSidebarRail>[0]> = {}) => {
  const onOpenRecent = vi.fn();
  render(
    <SidebarProvider>
      <div data-testid="open">
        <SidebarPlaces places={places} />
        <SidebarPlaces places={bisquePlaces} />
      </div>
      <CollapsedSidebarRail
        places={places}
        bisquePlaces={bisquePlaces}
        recentItems={[chat("a", "First chat"), chat("b", "Second chat")]}
        recentsState="ready"
        activeConversationId="b"
        onOpenRecent={onOpenRecent}
        account={<button type="button">Open account menu</button>}
        {...props}
      />
    </SidebarProvider>
  );
  return { onOpenRecent, rail: screen.getByRole("navigation", { name: "Collapsed navigation" }) };
};

describe("CollapsedSidebarRail", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.stubGlobal(
      "matchMedia",
      vi.fn((query: string) => ({
        matches: false,
        media: query,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }))
    );
  });

  it("holds the sidebar's places in the sidebar's order, each named by what its row says", () => {
    const { rail } = renderRail();
    const ids = (root: HTMLElement) =>
      [...root.querySelectorAll("[data-nav]")].map((item) => item.getAttribute("data-nav"));
    expect(ids(rail)).toEqual(["new-chat", "resources", "notes", "bisque"]);
    expect(ids(rail)).toEqual(ids(screen.getByTestId("open")));

    const resources = within(rail).getByRole("button", { name: "Resources" });
    expect(resources).toHaveAttribute("aria-current", "page");
    expect(within(rail).getByRole("button", { name: "New chat" })).toHaveAttribute(
      "aria-keyshortcuts",
      "Control+Shift+O Meta+Shift+O"
    );
    fireEvent.click(within(rail).getByRole("button", { name: "Notes" }));
    expect(places[2].onSelect).toHaveBeenCalledOnce();

    const bisque = within(rail).getByRole("link", { name: "Go to BisQue" });
    expect(bisque).toHaveAttribute("target", "_blank");
    expect(bisque).toHaveAttribute("rel", "noreferrer");
  });

  it("starts with the button that opens the sidebar and ends with the account", () => {
    const { rail } = renderRail();
    const names = within(rail)
      .getAllByRole("button")
      .map((button) => button.getAttribute("aria-label") ?? button.textContent);
    expect(names[0]).toBe("Expand sidebar");
    expect(names[names.length - 1]).toBe("Open account menu");
  });

  it("leaves out a place that leads nowhere", () => {
    const { rail } = renderRail({
      bisquePlaces: [
        { id: "bisque-unavailable", label: "BisQue links unavailable", icon: <svg />, disabled: true },
      ],
    });
    expect(rail.querySelector('[data-nav="bisque-unavailable"]')).toBeNull();
  });

  it("opens a recent chat and closes the list behind it", async () => {
    const { onOpenRecent, rail } = renderRail();
    fireEvent.click(within(rail).getByRole("button", { name: "Recents" }));
    const second = await screen.findByRole("button", { name: "Second chat" });
    expect(second).toHaveAttribute("aria-current", "page");
    fireEvent.click(screen.getByRole("button", { name: "First chat" }));
    expect(onOpenRecent).toHaveBeenCalledWith(expect.objectContaining({ id: "a" }));
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: "Second chat" })).not.toBeInTheDocument();
    });
  });

  it("says so when there are no chats", async () => {
    const { rail } = renderRail({ recentItems: [] });
    fireEvent.click(within(rail).getByRole("button", { name: "Recents" }));
    expect(await screen.findByText("No chats yet")).toBeInTheDocument();
  });

  it.each([
    ["loading", "Loading chats…"],
    ["failed", "Couldn’t load your chats"],
  ] as const)("does not call an account empty while its chats are %s", async (recentsState, words) => {
    const { rail } = renderRail({ recentItems: [], recentsState });
    fireEvent.click(within(rail).getByRole("button", { name: "Recents" }));
    expect(await screen.findByText(words)).toBeInTheDocument();
    expect(screen.queryByText("No chats yet")).not.toBeInTheDocument();
  });
});
