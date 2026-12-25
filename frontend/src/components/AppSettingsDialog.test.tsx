import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { CurrentUserResponse } from "@/types";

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

  it("links BisQue only with a name and a password, and forgets the password after a refusal", async () => {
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
    expect(screen.getByLabelText("Password")).toHaveValue("");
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

describe("AppSettingsDialog BisQue unlink", () => {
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
