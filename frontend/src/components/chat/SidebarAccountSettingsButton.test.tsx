import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SidebarProvider } from "@/components/ui/sidebar";
import { SidebarAccountSettingsButton } from "./SidebarAccountSettingsButton";

describe("SidebarAccountSettingsButton", () => {
  beforeEach(() => {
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

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  const props = {
    authUser: "researcher@example.com",
    authMode: "workos" as const,
    authIsAdmin: false,
    themePreference: "system" as const,
    onThemePreferenceChange: vi.fn(),
    onOpenUsage: vi.fn(),
    onOpenSettings: vi.fn(),
    onLogout: vi.fn(async () => undefined),
  };
  const openMenu = () =>
    fireEvent.pointerDown(screen.getByRole("button", { name: "Open account menu" }), {
      button: 0,
      ctrlKey: false,
    });

  it("changes the theme on the spot and leaves the menu open to compare", async () => {
    const onThemePreferenceChange = vi.fn();
    render(
      <SidebarProvider>
        <SidebarAccountSettingsButton {...props} onThemePreferenceChange={onThemePreferenceChange} />
      </SidebarProvider>
    );
    openMenu();
    const themes = await screen.findAllByRole("menuitemradio");
    expect(themes.map((theme) => theme.textContent)).toEqual(["System", "Light", "Dark"]);
    expect(themes.map((theme) => theme.getAttribute("aria-checked"))).toEqual([
      "true",
      "false",
      "false",
    ]);

    // Side by side, so the sideways keys walk them.
    themes[0].focus();
    fireEvent.keyDown(themes[0], { key: "ArrowRight" });
    expect(themes[1]).toHaveFocus();
    fireEvent.keyDown(themes[1], { key: "ArrowLeft" });
    expect(themes[0]).toHaveFocus();

    fireEvent.click(themes[2]);
    expect(onThemePreferenceChange).toHaveBeenCalledWith("dark");
    expect(screen.getByRole("menu")).toBeInTheDocument();
  });

  it("is the same menu in the collapsed rail, behind the avatar alone", async () => {
    render(
      <SidebarProvider>
        <SidebarAccountSettingsButton {...props} compact />
      </SidebarProvider>
    );
    expect(screen.queryByText("researcher")).not.toBeInTheDocument();
    openMenu();
    const items = await screen.findAllByRole("menuitem");
    expect(items.map((item) => item.textContent)).toEqual(["Usage", "Settings", "Sign out"]);
  });

  it("opens usage directly from the account menu, once the menu is gone", async () => {
    // The drawer under the menu is a modal layer too. Closing both in one step left the phone page with
    // `pointer-events: none` after Settings was closed.
    let menuOpen = true;
    const onOpenUsage = vi.fn(() => {
      menuOpen = screen.queryByRole("menu") !== null;
    });
    render(
      <SidebarProvider>
        <SidebarAccountSettingsButton {...props} onOpenUsage={onOpenUsage} />
      </SidebarProvider>
    );

    openMenu();
    fireEvent.click(await screen.findByRole("menuitem", { name: "Usage" }));

    await waitFor(() => expect(onOpenUsage).toHaveBeenCalledOnce());
    expect(menuOpen).toBe(false);
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Open account menu" })).toHaveFocus()
    );
  });

  it("goes nowhere when the menu is only dismissed", async () => {
    const onOpenUsage = vi.fn();
    const onOpenSettings = vi.fn();
    render(
      <SidebarProvider>
        <SidebarAccountSettingsButton
          {...props}
          onOpenUsage={onOpenUsage}
          onOpenSettings={onOpenSettings}
        />
      </SidebarProvider>
    );
    openMenu();
    fireEvent.keyDown(await screen.findByRole("menu"), { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("menu")).not.toBeInTheDocument());
    expect(onOpenUsage).not.toHaveBeenCalled();
    expect(onOpenSettings).not.toHaveBeenCalled();
  });

  it("exposes the current theme as a checked radio menu item", async () => {
    const onThemePreferenceChange = vi.fn();
    render(
      <SidebarProvider>
        <SidebarAccountSettingsButton {...props} onThemePreferenceChange={onThemePreferenceChange} />
      </SidebarProvider>
    );
    openMenu();

    const system = await screen.findByRole("menuitemradio", { name: "System" });
    const light = screen.getByRole("menuitemradio", { name: "Light" });
    const dark = screen.getByRole("menuitemradio", { name: "Dark" });

    expect(system).toHaveAttribute("aria-checked", "true");
    expect(light).toHaveAttribute("aria-checked", "false");
    expect(dark).toHaveAttribute("aria-checked", "false");

    fireEvent.click(dark);
    expect(onThemePreferenceChange).toHaveBeenCalledOnce();
    expect(onThemePreferenceChange).toHaveBeenCalledWith("dark");
  });
});
