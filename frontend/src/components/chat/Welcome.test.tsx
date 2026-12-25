import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { NOTICE_RECEIPTS_STORAGE_KEY } from "@/lib/noticeReceipts";

import {
  PRO_NOTICE_ID,
  ProNotice,
  WelcomeGreeting,
  WelcomeStarters,
  resumeWords,
  type WelcomePrimaryAction,
} from "./Welcome";

const receipts = () => JSON.parse(window.localStorage.getItem(NOTICE_RECEIPTS_STORAGE_KEY) ?? "null");

const renderNotice = (audienceId = "scientist@example.edu") => {
  const onTryPro = vi.fn(() => receipts());
  const onDismissed = vi.fn();
  const view = render(
    <ProNotice audienceId={audienceId} onTryPro={onTryPro} onDismissed={onDismissed} />
  );
  return { ...view, onTryPro, onDismissed };
};

beforeEach(() => {
  window.localStorage.clear();
});

describe("WelcomeGreeting", () => {
  it("asks one question under a greeting, with room for the drawing and the notice", () => {
    render(<WelcomeGreeting name="Ada" drawing={<i data-testid="grid" />} notice={<b>News</b>} />);
    expect(screen.getByRole("heading", { level: 2, name: "What are we working on?" })).toHaveClass(
      "welcome-question"
    );
    const order = [
      screen.getByTestId("grid"),
      screen.getByText("Welcome back, Ada"),
      screen.getByRole("heading"),
      screen.getByText("News"),
    ];
    for (let index = 1; index < order.length; index += 1) {
      expect(order[index - 1].compareDocumentPosition(order[index])).toBe(
        Node.DOCUMENT_POSITION_FOLLOWING
      );
    }
  });

  it("greets nobody by a made-up name", () => {
    render(<WelcomeGreeting name={null} />);
    expect(screen.queryByText(/Welcome back/)).not.toBeInTheDocument();
  });
});

describe("ProNotice", () => {
  it("keeps the receipt that earlier releases wrote", () => {
    expect(NOTICE_RECEIPTS_STORAGE_KEY).toBe("bisque.frontend.oneTimeNotices.v1");
    expect(PRO_NOTICE_ID).toBe("pro-mode-launch-2026-08-20");
    window.localStorage.setItem(
      NOTICE_RECEIPTS_STORAGE_KEY,
      JSON.stringify({ "scientist@example.edu:pro-mode-launch-2026-08-20": true })
    );
    renderNotice();
    expect(screen.queryByText("Pro is new.")).not.toBeInTheDocument();
  });

  it("closes once and for good, for this person only", () => {
    const first = renderNotice();
    fireEvent.click(screen.getByRole("button", { name: /^Dismiss/ }));
    expect(first.onDismissed).toHaveBeenCalledTimes(1);
    expect(first.onTryPro).not.toHaveBeenCalled();
    expect(screen.queryByText("Pro is new.")).not.toBeInTheDocument();

    first.unmount();
    const again = renderNotice();
    expect(screen.queryByText("Pro is new.")).not.toBeInTheDocument();
    again.unmount();
    renderNotice("another-scientist@example.edu");
    expect(screen.getByText("Pro is new.")).toBeInTheDocument();
  });

  it("writes the receipt before it turns Pro on, because Pro takes the notice away", () => {
    const { onTryPro } = renderNotice();
    fireEvent.click(screen.getByRole("button", { name: "Try Pro" }));
    expect(onTryPro).toHaveBeenCalledTimes(1);
    expect(onTryPro.mock.results[0].value).toEqual({
      [`scientist@example.edu:${PRO_NOTICE_ID}`]: true,
    });
  });

  it("is not used up by focus moving or by a layout that takes it away", () => {
    const view = renderNotice();
    fireEvent.focus(screen.getByRole("button", { name: "Try Pro" }));
    view.unmount();
    expect(receipts()).toBeNull();
    renderNotice();
    expect(screen.getByText("Pro is new.")).toBeInTheDocument();
  });

  it("keeps other receipts, and recovers from a store it cannot read", () => {
    window.localStorage.setItem(NOTICE_RECEIPTS_STORAGE_KEY, "null");
    renderNotice();
    // Another tab answers a different notice while this one is open.
    window.localStorage.setItem(NOTICE_RECEIPTS_STORAGE_KEY, JSON.stringify({ "a:b": true }));
    fireEvent.click(screen.getByRole("button", { name: /^Dismiss/ }));
    expect(receipts()).toEqual({ "a:b": true, [`scientist@example.edu:${PRO_NOTICE_ID}`]: true });
  });

  it("still closes when the browser blocks storage", () => {
    renderNotice();
    const setItem = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    fireEvent.click(screen.getByRole("button", { name: /^Dismiss/ }));
    setItem.mockRestore();
    expect(screen.queryByText("Pro is new.")).not.toBeInTheDocument();
  });
});

describe("WelcomeStarters", () => {
  const last: WelcomePrimaryAction = {
    conversationId: "conversation_1",
    kind: "continue",
    label: "Continue “Cell counts”",
    meta: null,
  };
  const setup = (overrides: Partial<Parameters<typeof WelcomeStarters>[0]> = {}) => {
    const props = {
      primaryAction: last,
      firstUse: false,
      onOpenConversation: vi.fn(),
      onDraftDashboard: vi.fn(),
      onOpenLens: vi.fn(),
      onConnectBisque: vi.fn(),
      ...overrides,
    };
    render(<WelcomeStarters {...props} />);
    return props;
  };

  it("puts the notice first, then the last conversation, then the starting points", () => {
    const { onOpenConversation } = setup({ notice: <p>News</p> });
    const [notice, resume, points] = [
      screen.getByText("News"),
      screen.getByRole("button", { name: "Continue “Cell counts”" }),
      screen.getByRole("button", { name: "Starting points" }),
    ];
    expect(notice.compareDocumentPosition(resume)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    expect(resume.compareDocumentPosition(points)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    expect(resume).toHaveAttribute("data-kind", "continue");
    expect(resume).toHaveAttribute("data-variant", "outline");
    expect(points).toHaveAttribute("data-variant", "ghost");
    fireEvent.click(resume);
    expect(onOpenConversation).toHaveBeenCalledWith("conversation_1");
  });

  it("says why a conversation is waiting", () => {
    setup({ primaryAction: { ...last, kind: "resume", label: "Resume “Cell counts”", meta: "Run in progress" } });
    expect(screen.getByRole("button", { name: /Resume “Cell counts”/ })).toHaveTextContent(
      "Run in progress"
    );
  });

  it("says what is waiting once", () => {
    // What Home called these before there was a name to give.
    for (const noName of ["", "New conversation", "Unsent draft"]) {
      expect(resumeWords("draft", noName)).toEqual({ label: "Resume unsent draft", meta: null });
      expect(resumeWords("active-run", noName)).toEqual({ label: "Resume active run", meta: null });
    }
    expect(resumeWords("draft", "Cell counts")).toEqual({
      label: "Resume draft in “Cell counts”",
      meta: null,
    });
    // The name alone does not say that a run is going.
    expect(resumeWords("active-run", "Cell counts")).toEqual({
      label: "Resume “Cell counts”",
      meta: "Run in progress",
    });
  });

  it("runs a starting point after the menu has let go of focus", async () => {
    const props = setup();
    for (const [name, choice] of [
      ["Draft a dashboard from my data", props.onDraftDashboard],
      ["Inspect an image in Lens", props.onOpenLens],
      ["Connect my BisQue library", props.onConnectBisque!],
    ] as const) {
      fireEvent.keyDown(screen.getByRole("button", { name: "Starting points" }), { key: "Enter" });
      fireEvent.click(await screen.findByRole("menuitem", { name }));
      await waitFor(() => expect(choice).toHaveBeenCalledTimes(1));
      expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    }
  });

  it("shows the starting points in the open when there is nothing to go back to", () => {
    const props = setup({ primaryAction: null, firstUse: true, onConnectBisque: undefined });
    const group = screen.getByRole("group", { name: "Starting points" });
    expect([...group.querySelectorAll("button")].map((button) => button.textContent)).toEqual([
      "Draft a dashboard from my data",
      "Inspect an image in Lens",
    ]);
    expect(screen.queryByRole("button", { name: "Starting points" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Inspect an image in Lens" }));
    expect(props.onOpenLens).toHaveBeenCalledTimes(1);
  });
});
