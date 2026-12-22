import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { UserTokenUsagePanel } from "./UserTokenUsagePanel";
import type { TokenUsageResponse } from "@/types";

const usage: TokenUsageResponse = {
  days: 365,
  summary: {
    lifetime_input_tokens: 400_000,
    lifetime_output_tokens: 445_000,
    lifetime_total_tokens: 845_000,
    peak_daily_total: 845_000,
    longest_task_seconds: 5700,
    current_streak_days: 1,
    longest_streak_days: 1,
    active_days: 1,
    last_active_day: "2026-06-17",
  },
  daily: [
    {
      day: "2026-06-17",
      input_tokens: 400_000,
      output_tokens: 445_000,
      total_tokens: 845_000,
      run_count: 1,
    },
  ],
};

const utcDay = (daysAgo: number): string =>
  new Date(Date.now() - daysAgo * 86_400_000).toISOString().slice(0, 10);

const point = (day: string, total_tokens: number) => ({
  day,
  input_tokens: total_tokens,
  output_tokens: 0,
  total_tokens,
  run_count: 1,
});

globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof ResizeObserver;

describe("UserTokenUsagePanel", () => {
  it("renders the usage summary and heatmap", () => {
    render(<UserTokenUsagePanel tokenUsage={usage} onRetry={vi.fn()} />);

    expect(screen.getByRole("heading", { name: "Usage" })).toBeInTheDocument();
    expect(screen.getByText("Across all runs")).toBeInTheDocument();
    expect(screen.getByText("Lifetime tokens")).toBeInTheDocument();
    expect(screen.getAllByText("845K")).toHaveLength(2);
    expect(screen.getByText("1h 35m")).toBeInTheDocument();
    expect(screen.getByText("Longest 1 day")).toBeInTheDocument();
    expect(screen.getByRole("slider", { name: "Token activity" })).toBeInTheDocument();
  });

  it("walks the days with the arrows and reads each one out", () => {
    render(
      <UserTokenUsagePanel tokenUsage={{ ...usage, daily: [point(utcDay(0), 1200), point(utcDay(7), 1)] }} onRetry={vi.fn()} />
    );
    const heatmap = screen.getByRole("slider", { name: "Token activity" });
    const today = heatmap.getAttribute("aria-valuenow");
    expect(heatmap).toHaveAttribute("aria-valuetext", expect.stringMatching(/: 1,200 tokens$/));

    fireEvent.keyDown(heatmap, { key: "ArrowLeft" });
    expect(heatmap).toHaveAttribute("aria-valuenow", String(Number(today) - 7));
    expect(heatmap).toHaveAttribute("aria-valuetext", expect.stringMatching(/: 1 token$/));
    // The same words stand beside the day for the eye.
    expect(screen.getAllByText("1 token").length).toBeGreaterThan(0);

    fireEvent.keyDown(heatmap, { key: "End" });
    fireEvent.keyDown(heatmap, { key: "ArrowRight" });
    expect(heatmap).toHaveAttribute("aria-valuenow", today ?? "");
    fireEvent.blur(heatmap);
    expect(screen.queryByText("1,200 tokens")).not.toBeInTheDocument();
  });

  it("counts by day, by week and up to a day", () => {
    render(
      <UserTokenUsagePanel tokenUsage={{ ...usage, daily: [point(utcDay(0), 200), point(utcDay(14), 50)] }} onRetry={vi.fn()} />
    );
    const heatmap = screen.getByRole("slider", { name: "Token activity" });
    fireEvent.click(screen.getByRole("radio", { name: "Weekly" }));
    expect(heatmap).toHaveAttribute("aria-valuetext", expect.stringMatching(/^Week of .*: 200 tokens$/));
    fireEvent.click(screen.getByRole("radio", { name: "Cumulative" }));
    expect(heatmap).toHaveAttribute("aria-valuetext", expect.stringMatching(/^By .*: 250 tokens$/));
  });

  it("says what happened when there is nothing to show", () => {
    const onRetry = vi.fn();
    const { rerender } = render(<UserTokenUsagePanel tokenUsage={null} loading onRetry={onRetry} />);
    expect(screen.getByText("Loading your usage")).toBeInTheDocument();

    rerender(<UserTokenUsagePanel tokenUsage={null} error="connection refused" onRetry={onRetry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Couldn’t load your usage");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();

    rerender(
      <UserTokenUsagePanel
        tokenUsage={{ ...usage, summary: { ...usage.summary, lifetime_total_tokens: 0 }, daily: [] }}
        onRetry={onRetry}
      />
    );
    expect(screen.getByRole("heading", { name: "No tokens used yet" })).toBeInTheDocument();
    expect(screen.queryByText("Lifetime tokens")).not.toBeInTheDocument();
  });
});
