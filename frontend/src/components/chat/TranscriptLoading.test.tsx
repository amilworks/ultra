import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { TranscriptLoading } from "./TranscriptLoading";

describe("TranscriptLoading", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("draws two turns, and only says so once the wait is long enough to notice", () => {
    vi.useFakeTimers();
    const { container } = render(<TranscriptLoading />);
    expect(container.firstElementChild).toHaveAttribute("aria-busy", "true");
    // The column the chat will stand in, so nothing moves sideways when it arrives.
    expect(container.firstElementChild).toHaveClass("chat-width-frame");
    // Per turn: a question at the end of the line, a run line and three lines of answer.
    expect(container.querySelectorAll('[data-slot="skeleton"]')).toHaveLength(10);
    expect(container.querySelectorAll('[data-slot="skeleton"].self-end')).toHaveLength(2);

    // A screen reader hears it at once; the eye gets the words after two seconds.
    const words = screen.getByRole("status");
    expect(words).toHaveTextContent("Loading chat…");
    expect(words).toHaveClass("sr-only");
    act(() => {
      vi.advanceTimersByTime(2_000);
    });
    expect(words).not.toHaveClass("sr-only");
  });
});
