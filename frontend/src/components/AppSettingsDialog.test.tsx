import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { CurrentUserResponse, TokenUsageResponse } from "@/types";

import { FILE } from "../../scripts/licenses.mjs";
import { AppSettingsDialog } from "./AppSettingsDialog";

const currentUser: CurrentUserResponse = {
  user: {
    user_id: "user_ada",
    email: "ada@example.com",
    display_name: "Dr. Ada Lovelace",
    role: "user",
  },
  profile: {
    display_name: "Dr. Ada Lovelace",
    title: "Principal Investigator",
    institution: "UCSB Vision Research Lab",
    research_interests: "Cell segmentation",
    bio: "I run a microscopy lab.",
  },
};

HTMLElement.prototype.scrollIntoView ??= vi.fn();

/** The page list is rows beside the page on a desktop and a line of tabs on a phone. */
const setPhone = (phone: boolean): void => {
  vi.stubGlobal(
    "matchMedia",
    vi.fn((query: string) => ({
      matches: phone && query.includes("max-width"),
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }))
  );
  vi.stubGlobal("innerWidth", phone ? 390 : 1280);
};

beforeEach(() => {
  setPhone(false);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

const settings = (props: Partial<Parameters<typeof AppSettingsDialog>[0]> = {}) => (
  <AppSettingsDialog
    open
    onOpenChange={vi.fn()}
    authUser="ada@example.com"
    authMode="workos"
    authIsAdmin={false}
    bisqueCredentialsLinked={false}
    themePreference="system"
    bisqueNavLinks={null}
    onThemePreferenceChange={vi.fn()}
    onOpenAdmin={vi.fn()}
    onLogout={vi.fn(async () => undefined)}
    onUnlinkBisqueAccount={vi.fn(async () => undefined)}
    onLinkBisqueAccount={vi.fn(async () => ({ imageCount: 0 }))}
    formatError={(error) => (error instanceof Error ? error.message : "unknown")}
    {...props}
  />
);

describe("AppSettingsDialog pages", () => {
  it("applies the theme at once and opens without lighting a control", () => {
    const onThemePreferenceChange = vi.fn();
    render(settings({ onThemePreferenceChange }));
    expect(screen.getByRole("dialog", { name: "Settings" })).toHaveFocus();
    fireEvent.click(screen.getByRole("radio", { name: "Dark" }));
    expect(onThemePreferenceChange).toHaveBeenCalledWith("dark");
    expect(screen.queryByRole("button", { name: /save/i })).not.toBeInTheDocument();
  });

  it("leads to the licenses of the packages and fonts in the page", () => {
    render(settings({ initialTab: "about" }));
    expect(screen.getByRole("link", { name: "Licenses" })).toHaveAttribute("href", `/${FILE}`);
  });

  it("lists its pages as rows on a desktop and as a line of tabs on a phone", () => {
    const names = ["General", "Account", "BisQue", "About"];
    const { unmount } = render(settings());
    const list = screen.getByRole("tablist", { name: "Settings pages" });
    expect(list).toHaveAttribute("aria-orientation", "vertical");
    expect(list).toHaveAttribute("data-variant", "rows");
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual(names);
    unmount();

    setPhone(true);
    render(settings());
    const line = screen.getByRole("tablist", { name: "Settings pages" });
    expect(line).toHaveAttribute("aria-orientation", "horizontal");
    expect(line).toHaveAttribute("data-variant", "line");
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual(names);
  });

  it("never offers an empty profile to save over one that did not load", async () => {
    const loadProfile = vi
      .fn<() => Promise<CurrentUserResponse>>()
      .mockRejectedValueOnce(new Error("503"))
      .mockResolvedValue(currentUser);
    render(settings({ initialTab: "profile", loadProfile, saveProfile: vi.fn() }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn’t load your profile");
    expect(screen.queryByRole("button", { name: "Save profile" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Institution")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByLabelText("Institution")).toHaveValue("UCSB Vision Research Lab");
    expect(loadProfile).toHaveBeenCalledTimes(2);
  });

  it("loads the usage again when that failed, and Escape leaves the page from the days", async () => {
    const usage: TokenUsageResponse = {
      days: 365,
      summary: {
        lifetime_input_tokens: 800,
        lifetime_output_tokens: 400,
        lifetime_total_tokens: 1200,
        active_days: 1,
        peak_daily_total: 1200,
        current_streak_days: 1,
        longest_streak_days: 1,
        longest_task_seconds: 60,
      },
      daily: [],
    };
    const loadTokenUsage = vi
      .fn<() => Promise<TokenUsageResponse>>()
      .mockRejectedValueOnce(new Error("503"))
      .mockResolvedValue(usage);
    const onOpenChange = vi.fn();
    render(settings({ initialTab: "usage", loadTokenUsage, onOpenChange }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn’t load your usage");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    const days = await screen.findByRole("slider", { name: "Token activity" });
    expect(loadTokenUsage).toHaveBeenCalledTimes(2);

    act(() => days.focus());
    fireEvent.keyDown(days, { key: "ArrowLeft" });
    expect(await screen.findByRole("tooltip")).toBeInTheDocument();
    fireEvent.keyDown(days, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("tooltip")).not.toBeInTheDocument());
    expect(onOpenChange).not.toHaveBeenCalled();
    expect(days).toHaveFocus();
    fireEvent.keyDown(days, { key: "Escape" });
    expect(onOpenChange).toHaveBeenCalledWith(false);
  });

  it("offers Admin to administrators alone", () => {
    const onOpenAdmin = vi.fn();
    const onOpenChange = vi.fn();
    const { rerender } = render(settings({ initialTab: "account", onOpenAdmin, onOpenChange }));
    expect(screen.getByRole("button", { name: "Sign out" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Open Admin" })).not.toBeInTheDocument();

    rerender(settings({ initialTab: "account", onOpenAdmin, onOpenChange, authIsAdmin: true }));
    fireEvent.click(screen.getByRole("button", { name: "Open Admin" }));
    expect(onOpenChange).toHaveBeenCalledWith(false);
    expect(onOpenAdmin).toHaveBeenCalledOnce();
  });

  it("links BisQue only with a name and a password, and keeps both after a refusal", async () => {
    const onLinkBisqueAccount = vi.fn(async () => {
      throw new Error("Incorrect username or password.");
    });
    render(settings({ initialTab: "bisque", onLinkBisqueAccount }));
    const link = screen.getByRole("button", { name: "Link account" });
    expect(link).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(link);
    expect(onLinkBisqueAccount).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Username"), { target: { value: " ada " } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-value" } });
    expect(link).not.toHaveAttribute("aria-disabled");
    fireEvent.click(link);

    expect(onLinkBisqueAccount).toHaveBeenCalledWith({ username: "ada", password: "test-value" });
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn’t link your BisQue account");
    expect(screen.getByRole("alert")).toHaveTextContent("Incorrect username or password.");
    expect(screen.getByLabelText("Password")).toHaveValue("test-value");
    expect(screen.getByLabelText("Username")).toHaveValue(" ada ");
  });
});

describe("AppSettingsDialog Profile save", () => {
  it("keeps the save control focusable while a failed request can be retried", async () => {
    let rejectSave: (reason?: unknown) => void = () => undefined;
    const saveProfile = vi.fn(
      () =>
        new Promise<CurrentUserResponse>((_resolve, reject) => {
          rejectSave = reject;
        })
    );

    render(
      <AppSettingsDialog
        open
        onOpenChange={vi.fn()}
        initialTab="profile"
        authUser="ada@example.com"
        authMode="workos"
        authIsAdmin={false}
        bisqueCredentialsLinked={false}
        themePreference="system"
        bisqueNavLinks={null}
        onThemePreferenceChange={vi.fn()}
        onOpenAdmin={vi.fn()}
        onLogout={vi.fn(async () => undefined)}
        onUnlinkBisqueAccount={vi.fn(async () => undefined)}
        onLinkBisqueAccount={vi.fn(async () => ({ imageCount: 0 }))}
        loadProfile={vi.fn(async () => currentUser)}
        saveProfile={saveProfile}
        formatError={(error) =>
          error instanceof Error ? error.message : "Unable to save profile"
        }
      />
    );

    const saveButton = await screen.findByRole("button", { name: "Save profile" });
    const reveal = vi.spyOn(HTMLElement.prototype, "scrollIntoView");
    saveButton.focus();
    fireEvent.click(saveButton);

    await waitFor(() => expect(saveButton).toHaveAccessibleName("Saving…"));
    expect(saveButton).toHaveFocus();
    expect(saveButton).not.toBeDisabled();
    expect(saveButton).toHaveAttribute("aria-disabled", "true");

    fireEvent.click(saveButton);
    expect(saveProfile).toHaveBeenCalledTimes(1);

    await act(async () => {
      rejectSave(new Error("Profile service unavailable"));
    });

    await waitFor(() => expect(saveButton).toHaveAccessibleName("Save profile"));
    expect(saveButton).toHaveFocus();
    expect(saveButton).not.toHaveAttribute("aria-disabled");
    // What happened in words; the service's own message is folded away.
    expect(screen.getByRole("alert")).toHaveTextContent("Couldn’t save your profile");
    expect(screen.queryByText("Profile service unavailable")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    expect(screen.getByText("Profile service unavailable")).toBeInTheDocument();
    // The message pushes the button down, so the row it stands on is brought back into view.
    expect(reveal).toHaveBeenCalledOnce();
    expect(reveal.mock.contexts[0]).toBe(saveButton.parentElement);

    saveProfile.mockResolvedValueOnce(currentUser);
    fireEvent.click(saveButton);

    await waitFor(() => expect(saveProfile).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(saveButton).toHaveAccessibleName("Saved"));
    expect(saveButton).toHaveFocus();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Profile saved");

    // Typing again is a change that is not saved yet.
    fireEvent.change(screen.getByLabelText("Institution"), { target: { value: "Another lab" } });
    expect(saveButton).toHaveAccessibleName("Save profile");
  });
});

describe("AppSettingsDialog BisQue link", () => {
  it("keeps pending controls focusable and leaves a failed attempt ready to retry", async () => {
    let rejectLink: (reason?: unknown) => void = () => undefined;
    const onLinkBisqueAccount = vi.fn(
      () =>
        new Promise<{ imageCount: number }>((_resolve, reject) => {
          rejectLink = reject;
        })
    );
    render(settings({ initialTab: "bisque", onLinkBisqueAccount }));

    const usernameInput = screen.getByLabelText("Username");
    const passwordInput = screen.getByLabelText("Password");
    const linkForm = passwordInput.closest("form") as HTMLFormElement;
    fireEvent.change(usernameInput, { target: { value: "ada" } });
    fireEvent.change(passwordInput, { target: { value: "secret" } });

    const linkButton = screen.getByRole("button", { name: "Link account" });
    linkButton.focus();
    fireEvent.click(linkButton);

    await waitFor(() => expect(linkButton).toHaveAccessibleName("Linking…"));
    expect(linkButton).toHaveFocus();
    expect(linkButton).not.toBeDisabled();
    expect(linkButton).toHaveAttribute("aria-disabled", "true");
    expect(usernameInput).not.toBeDisabled();
    expect(usernameInput).toHaveAttribute("readonly");
    expect(usernameInput).toHaveAttribute("aria-disabled", "true");
    expect(passwordInput).not.toBeDisabled();
    expect(passwordInput).toHaveAttribute("readonly");
    expect(passwordInput).toHaveAttribute("aria-disabled", "true");

    fireEvent.submit(linkForm);
    expect(onLinkBisqueAccount).toHaveBeenCalledTimes(1);

    await act(async () => {
      rejectLink(new Error("BisQue authentication unavailable"));
    });

    await waitFor(() => expect(linkButton).toHaveAccessibleName("Link account"));
    expect(linkButton).toHaveFocus();
    expect(linkButton).not.toBeDisabled();
    expect(linkButton).not.toHaveAttribute("aria-disabled");
    expect(passwordInput).toHaveValue("secret");
    expect(passwordInput).not.toHaveAttribute("readonly");
    expect(passwordInput).not.toHaveAttribute("aria-disabled");
    expect(screen.getByText("BisQue authentication unavailable")).toBeVisible();

    onLinkBisqueAccount.mockResolvedValueOnce({ imageCount: 3 });
    passwordInput.focus();
    fireEvent.submit(linkForm);

    await waitFor(() => expect(onLinkBisqueAccount).toHaveBeenCalledTimes(2));
  });

  it("links an account whose images could not be counted, and forgets its password", async () => {
    const onLinkBisqueAccount = vi.fn(async () => ({ imageCount: null }));
    const props = { initialTab: "bisque" as const, onLinkBisqueAccount };
    const { rerender } = render(settings(props));
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "ada" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "secret" } });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Link account" }));
    });

    rerender(settings({ ...props, bisqueCredentialsLinked: true }));
    expect(screen.getByText("BisQue account linked")).toBeInTheDocument();
    expect(screen.getByText(/Its images couldn’t be counted\./)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    rerender(settings(props));
    expect(screen.getByLabelText("Password")).toHaveValue("");
  });
});

describe("AppSettingsDialog BisQue unlink", () => {
  it("reflects a parent-owned unlink continuation and blocks duplicate requests", () => {
    const onUnlinkBisqueAccount = vi.fn(async () => undefined);
    render(
      settings({
        initialTab: "bisque",
        bisqueCredentialsLinked: true,
        bisqueUnlinkPending: true,
        onUnlinkBisqueAccount,
      })
    );

    const unlinkButton = screen.getByRole("button", { name: "Unlinking…" });
    expect(unlinkButton).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(unlinkButton);
    expect(onUnlinkBisqueAccount).not.toHaveBeenCalled();
  });

  it("focuses the credential form after a successful unlink", async () => {
    const onUnlinkBisqueAccount = vi.fn(async () => undefined);
    const props = { initialTab: "bisque" as const, onUnlinkBisqueAccount };
    const { rerender } = render(settings({ ...props, bisqueCredentialsLinked: true }));

    const unlinkButton = screen.getByRole("button", { name: "Unlink account" });
    unlinkButton.focus();
    fireEvent.click(unlinkButton);
    await waitFor(() => expect(onUnlinkBisqueAccount).toHaveBeenCalledTimes(1));

    rerender(settings({ ...props, bisqueCredentialsLinked: false }));

    await waitFor(() => expect(screen.getByLabelText("Username")).toHaveFocus());
  });

  it("keeps the unlink control focusable while a failed request can be retried", async () => {
    let rejectUnlink: (reason?: unknown) => void = () => undefined;
    const onUnlinkBisqueAccount = vi.fn(
      () =>
        new Promise<void>((_resolve, reject) => {
          rejectUnlink = reject;
        })
    );

    render(
      <AppSettingsDialog
        open
        onOpenChange={vi.fn()}
        initialTab="bisque"
        authUser="ada@example.com"
        authMode="workos"
        authIsAdmin={false}
        bisqueCredentialsLinked
        themePreference="system"
        bisqueNavLinks={null}
        onThemePreferenceChange={vi.fn()}
        onOpenAdmin={vi.fn()}
        onLogout={vi.fn(async () => undefined)}
        onUnlinkBisqueAccount={onUnlinkBisqueAccount}
        onLinkBisqueAccount={vi.fn(async () => ({ imageCount: 0 }))}
        formatError={(error) =>
          error instanceof Error ? error.message : "Unable to unlink BisQue"
        }
      />
    );

    const unlinkButton = screen.getByRole("button", { name: "Unlink account" });
    unlinkButton.focus();
    fireEvent.click(unlinkButton);

    await waitFor(() => expect(unlinkButton).toHaveAccessibleName("Unlinking…"));
    expect(unlinkButton).toHaveFocus();
    expect(unlinkButton).not.toBeDisabled();
    expect(unlinkButton).toHaveAttribute("aria-disabled", "true");

    fireEvent.click(unlinkButton);
    expect(onUnlinkBisqueAccount).toHaveBeenCalledTimes(1);

    await act(async () => {
      rejectUnlink(new Error("BisQue service unavailable"));
    });

    await waitFor(() => expect(unlinkButton).toHaveAccessibleName("Unlink account"));
    expect(unlinkButton).toHaveFocus();
    expect(unlinkButton).not.toHaveAttribute("aria-disabled");
    expect(screen.getByText("BisQue account linked")).toBeInTheDocument();
    const errorMessage = screen.getByText("BisQue service unavailable");
    expect(errorMessage).toBeVisible();

    onUnlinkBisqueAccount.mockResolvedValueOnce(undefined);
    fireEvent.click(unlinkButton);

    await waitFor(() => expect(onUnlinkBisqueAccount).toHaveBeenCalledTimes(2));
  });
});

describe("AppSettingsDialog page strip on a phone", () => {
  const horizontalRect = (left: number, right: number): DOMRect =>
    ({
      x: left,
      y: 0,
      top: 0,
      right,
      bottom: 40,
      left,
      width: right - left,
      height: 40,
      toJSON: () => ({}),
    }) as DOMRect;

  const renderStrip = (initialTab: "about" | "usage") => {
    render(settings({ initialTab }));
    const strip = screen.getByRole("tablist", { name: "Settings pages" });
    vi.spyOn(strip, "getBoundingClientRect").mockReturnValue(horizontalRect(20, 370));
    Object.defineProperty(strip, "scrollLeft", { configurable: true, writable: true, value: 0 });
    return strip;
  };

  beforeEach(() => {
    setPhone(true);
  });

  it("keeps the open page visible when the strip narrows", () => {
    let notifyResize: ResizeObserverCallback | null = null;
    const observeList = vi.fn();
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(callback: ResizeObserverCallback) {
          notifyResize = callback;
        }

        observe = observeList;
        unobserve = vi.fn();
        disconnect = vi.fn();
      }
    );
    const strip = renderStrip("about");
    const aboutTab = screen.getByRole("tab", { name: "About" });
    const aboutBounds = vi
      .spyOn(aboutTab, "getBoundingClientRect")
      .mockReturnValue(horizontalRect(510, 600.2));
    act(() => {
      aboutTab.focus();
    });

    expect(observeList).toHaveBeenCalledWith(strip);
    expect(notifyResize).not.toBeNull();
    act(() => {
      notifyResize?.([], {} as ResizeObserver);
    });

    expect(aboutTab).toHaveFocus();
    expect(aboutTab).toHaveAttribute("aria-selected", "true");
    expect(strip.scrollLeft).toBe(231);

    aboutBounds.mockReturnValue(horizontalRect(40, 130));
    strip.scrollLeft = 17;
    act(() => {
      notifyResize?.([], {} as ResizeObserver);
    });
    expect(strip.scrollLeft).toBe(17);
  });

  it("brings a page chosen in the strip fully into view", async () => {
    // The strip never resizes here, so only the choice can move it.
    const strip = renderStrip("usage");
    const aboutTab = screen.getByRole("tab", { name: "About" });
    const generalTab = screen.getByRole("tab", { name: "General" });
    vi.spyOn(aboutTab, "getBoundingClientRect").mockReturnValue(horizontalRect(330, 420.4));
    vi.spyOn(generalTab, "getBoundingClientRect").mockReturnValue(horizontalRect(-12.5, 60));

    // Keyboard: focusing a tab selects it, and the partly hidden tab scrolls in.
    await act(async () => {
      aboutTab.focus();
    });
    expect(aboutTab).toHaveAttribute("aria-selected", "true");
    expect(strip.scrollLeft).toBe(51);

    // Pointer: pressing a tab selects it, focused or not.
    await act(async () => {
      fireEvent.mouseDown(generalTab);
    });
    expect(generalTab).toHaveAttribute("aria-selected", "true");
    expect(strip.scrollLeft).toBe(51 - 33);
  });

  it("measures from the column, because the strip hangs out to the left of it", async () => {
    const strip = renderStrip("about");
    vi.spyOn(strip.parentElement as HTMLElement, "getBoundingClientRect").mockReturnValue(
      horizontalRect(28, 370)
    );
    const generalTab = screen.getByRole("tab", { name: "General" });
    vi.spyOn(generalTab, "getBoundingClientRect").mockReturnValue(horizontalRect(20, 92));
    strip.scrollLeft = 40;

    await act(async () => {
      generalTab.focus();
    });
    expect(strip.scrollLeft).toBe(32);
  });
});
