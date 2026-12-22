import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AuthScreenLoadingFallback, WorkOSRedirectScreen } from "./AuthShellScreens";

const quiet = { checking: false, loading: false, onRetry: vi.fn() };

describe("signed-out waiting screens", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("shows only the mark for a wait nobody notices, and words for a longer one", () => {
    // The check runs at every start of the app: a card of words would flash each time.
    const { rerender } = render(<WorkOSRedirectScreen {...quiet} checking loading />);
    const words = screen.getByRole("status");
    expect(words).toHaveTextContent("Checking your session…");
    expect(words).toHaveClass("sr-only");

    act(() => {
      vi.advanceTimersByTime(2_000);
    });
    expect(screen.getByRole("status")).not.toHaveClass("sr-only");

    // The next wait starts its own two seconds.
    rerender(<WorkOSRedirectScreen {...quiet} loading />);
    expect(screen.getByRole("status")).toHaveTextContent("Opening sign in…");
    expect(screen.getByRole("status")).toHaveClass("sr-only");

    rerender(<AuthScreenLoadingFallback />);
    expect(screen.getByRole("status")).toHaveTextContent("Opening sign in…");
  });

  it("offers another try when sign in did not open", () => {
    const onRetry = vi.fn();
    render(
      <WorkOSRedirectScreen
        {...quiet}
        errorMessage="The sign-in service did not answer."
        onRetry={onRetry}
      />
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Unable to open WorkOS");
    expect(screen.getByRole("alert")).toHaveTextContent("The sign-in service did not answer.");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("does not call an account that waits for approval an error", () => {
    const { rerender } = render(
      <WorkOSRedirectScreen
        {...quiet}
        statusMessage="Your account request is pending administrator approval."
        errorMessage="ignored while the account waits"
      />
    );
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Account not yet available");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();

    rerender(<WorkOSRedirectScreen {...quiet} loading statusMessage="Pending." />);
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });
});
