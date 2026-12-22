import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { AuthScreen } from "./AuthScreen";

describe("AuthScreen", () => {
  it("names the screen and keeps its one line of hero copy still", () => {
    vi.useFakeTimers();
    try {
      const { container } = render(
        <AuthScreen
          bisqueRoot="https://bisque.example.org"
          loading={false}
          onAuthenticate={vi.fn()}
          onRequestAccount={vi.fn()}
        />
      );

      expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Sign in to Ultra");
      expect(screen.getByRole("heading", { name: "Build the future" })).toBeInTheDocument();

      const before = container.innerHTML;
      vi.advanceTimersByTime(60_000);
      expect(container.innerHTML).toBe(before);
    } finally {
      vi.useRealTimers();
    }
  });

  it("goes from the BisQue link to the segment to the fields to the button", () => {
    render(
      <AuthScreen
        bisqueRoot="https://bisque.example.org"
        loading={false}
        onAuthenticate={vi.fn()}
        onRequestAccount={vi.fn()}
      />
    );
    const stops = [
      screen.getByRole("link", { name: "Open bisque.example.org" }),
      // One stop; it hands the focus to the choice that is on.
      screen.getByRole("tablist", { name: "Authentication mode" }),
      screen.getByLabelText("Username"),
      screen.getByLabelText("Password"),
      screen.getByRole("button", { name: "Sign in" }),
    ];
    const reachable = [
      ...document.querySelectorAll<HTMLElement>("a[href], button, input, [tabindex]"),
    ].filter((element) => element.tabIndex >= 0);
    expect(reachable).toEqual(stops);
  });

  it("says what is missing, and what the service answered", async () => {
    const onAuthenticate = vi.fn();
    const props = {
      bisqueRoot: "https://bisque.example.org",
      loading: false,
      onAuthenticate,
      onRequestAccount: vi.fn(),
    };
    const { rerender } = render(<AuthScreen {...props} />);

    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Username and password are required.");
    expect(onAuthenticate).not.toHaveBeenCalled();

    // Moving to the other form starts it clean.
    fireEvent.mouseDown(screen.getByRole("tab", { name: "Request an account" }), { button: 0 });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Request an account" }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Name, email, and affiliation are required."
    );

    fireEvent.mouseDown(screen.getByRole("tab", { name: "Sign in" }), { button: 0 });
    rerender(<AuthScreen {...props} errorMessage="Incorrect username or password." />);
    expect(screen.getByRole("alert")).toHaveTextContent("Couldn’t sign in");
    expect(screen.getByRole("alert")).toHaveTextContent("Incorrect username or password.");
  });

  it("keeps the service's answer with the form that asked", () => {
    const props = {
      bisqueRoot: "https://bisque.example.org",
      loading: false,
      onAuthenticate: vi.fn(),
      onRequestAccount: vi.fn(),
    };
    const { rerender } = render(<AuthScreen {...props} />);
    const open = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }), { button: 0 });
    const fill = (fields: Record<string, string>) => {
      for (const [label, value] of Object.entries(fields)) {
        fireEvent.change(screen.getByLabelText(label), { target: { value } });
      }
    };

    fill({ Username: "ada", Password: "wrong" });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    rerender(<AuthScreen {...props} errorMessage="Incorrect username or password." />);
    expect(screen.getByRole("alert")).toHaveTextContent("Couldn’t sign in");

    // Nothing was sent from here yet.
    open("Request an account");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    open("Sign in");
    expect(screen.getByRole("alert")).toHaveTextContent("Incorrect username or password.");

    open("Request an account");
    fill({ Name: "Ada Lovelace", Email: "ada@example.org", Affiliation: "Analytical Engine Lab" });
    fireEvent.click(screen.getByRole("button", { name: "Request an account" }));
    rerender(<AuthScreen {...props} errorMessage="The request could not be stored." />);
    expect(screen.getByRole("alert")).toHaveTextContent("Couldn’t send your request");
    open("Sign in");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("waits in words, on the button that was pressed", () => {
    render(
      <AuthScreen
        bisqueRoot="https://bisque.example.org"
        loading
        onAuthenticate={vi.fn()}
        onRequestAccount={vi.fn()}
      />
    );
    expect(screen.getByRole("button", { name: "Signing in…" })).toBeDisabled();
    expect(screen.getByLabelText("Username")).toBeDisabled();
  });

  it("uses a hosted WorkOS sign-in surface without credential fields", () => {
    render(
      <AuthScreen
        authProvider="workos"
        bisqueRoot="https://bisque.example.org"
        loading={false}
        onAuthenticate={vi.fn()}
        onRequestAccount={vi.fn()}
        onStartHostedAuth={vi.fn()}
      />
    );

    expect(screen.getByRole("button", { name: /sign in with workos/i })).toBeInTheDocument();
    expect(screen.queryByLabelText(/username/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/password/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /continue as guest/i })).not.toBeInTheDocument();
  });

  it("presents local guest intake as an account request", () => {
    render(
      <AuthScreen
        bisqueRoot="https://bisque.example.org"
        loading={false}
        onAuthenticate={vi.fn()}
        onRequestAccount={vi.fn()}
      />
    );

    const requestTab = screen.getByRole("tab", { name: "Request an account" });
    expect(screen.queryByText(/continue as guest/i)).not.toBeInTheDocument();

    fireEvent.mouseDown(requestTab, { button: 0 });

    expect(requestTab).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Request an account");
    expect(screen.getByRole("button", { name: "Request an account" })).toBeInTheDocument();
    expect(screen.getByText(/administrator can review access/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/affiliation/i)).toBeInTheDocument();
  });

  it("exposes authentication modes as keyboard-navigable tabs", async () => {
    render(
      <AuthScreen
        bisqueRoot="https://bisque.example.org"
        loading={false}
        onAuthenticate={vi.fn()}
        onRequestAccount={vi.fn()}
      />
    );

    const tablist = screen.getByRole("tablist", { name: "Authentication mode" });
    const signInTab = within(tablist).getByRole("tab", { name: "Sign in" });
    const requestAccountTab = within(tablist).getByRole("tab", { name: "Request an account" });

    expect(signInTab).toHaveAttribute("aria-selected", "true");
    expect(requestAccountTab).toHaveAttribute("aria-selected", "false");
    const authPanel = screen.getByRole("tabpanel", { name: "Sign in" });
    expect(signInTab).toHaveAttribute("aria-controls", authPanel.id);
    expect(requestAccountTab).toHaveAttribute("aria-controls", authPanel.id);

    // One stop in the Tab order. It hands the focus to the choice that is on.
    expect(tablist).toHaveAttribute("tabindex", "0");
    act(() => tablist.focus());
    expect(signInTab).toHaveFocus();
    expect(signInTab).toHaveAttribute("tabindex", "0");
    expect(requestAccountTab).toHaveAttribute("tabindex", "-1");

    fireEvent.keyDown(signInTab, { key: "ArrowRight" });

    await waitFor(() => expect(requestAccountTab).toHaveFocus());
    expect(requestAccountTab).toHaveAttribute("aria-selected", "true");
    expect(requestAccountTab).toHaveAttribute("tabindex", "0");
    expect(signInTab).toHaveAttribute("tabindex", "-1");
    expect(screen.getByRole("tabpanel", { name: "Request an account" })).toBe(authPanel);
    expect(requestAccountTab).toHaveAttribute("aria-controls", authPanel.id);
    expect(screen.getByLabelText("Affiliation")).toBeInTheDocument();

    fireEvent.keyDown(requestAccountTab, { key: "Home" });

    await waitFor(() => expect(signInTab).toHaveFocus());
    expect(signInTab).toHaveAttribute("aria-selected", "true");

    fireEvent.keyDown(signInTab, { key: "End" });

    await waitFor(() => expect(requestAccountTab).toHaveFocus());
    expect(requestAccountTab).toHaveAttribute("aria-selected", "true");
  });

  it("submits account requests instead of creating a guest session", () => {
    const onRequestAccount = vi.fn();
    render(
      <AuthScreen
        bisqueRoot="https://bisque.example.org"
        loading={false}
        onAuthenticate={vi.fn()}
        onRequestAccount={onRequestAccount}
      />
    );

    fireEvent.mouseDown(screen.getByRole("tab", { name: "Request an account" }), { button: 0 });
    fireEvent.change(screen.getByLabelText("Name"), {
      target: { value: "Ada Lovelace" },
    });
    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "ada@example.org" },
    });
    fireEvent.change(screen.getByLabelText("Affiliation"), {
      target: { value: "Analytical Engine Lab" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Request an account" }));

    expect(onRequestAccount).toHaveBeenCalledWith({
      name: "Ada Lovelace",
      email: "ada@example.org",
      affiliation: "Analytical Engine Lab",
    });
  });

  it("shows account approval status messages without marking them as form errors", () => {
    render(
      <AuthScreen
        bisqueRoot="https://bisque.example.org"
        loading={false}
        statusMessage="Your account request is pending administrator approval."
        onAuthenticate={vi.fn()}
        onRequestAccount={vi.fn()}
      />
    );

    expect(screen.getByRole("status")).toHaveTextContent(/pending administrator approval/i);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("puts the person back in the field they pressed Enter in when sign-in is refused", async () => {
    const screenWith = (loading: boolean, errorMessage: string | null) => (
      <AuthScreen
        bisqueRoot="https://bisque.example.org"
        loading={loading}
        errorMessage={errorMessage}
        onAuthenticate={vi.fn()}
        onRequestAccount={vi.fn()}
      />
    );
    const { rerender } = render(screenWith(false, null));
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "ada" } });
    const password = screen.getByLabelText("Password");
    fireEvent.change(password, { target: { value: "wrong" } });
    password.focus();
    fireEvent.submit(password.closest("form")!);
    rerender(screenWith(true, null));
    // A browser takes the focus from a field that goes off. jsdom leaves it there.
    password.blur();
    rerender(screenWith(false, "Incorrect username or password"));
    await waitFor(() => expect(password).toHaveFocus());
  });
});
