import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { RunLine } from "./RunLine";

const usage = { input_tokens: 41_230, output_tokens: 2_210, total_tokens: 43_440, model: "deepseek" };

describe("RunLine", () => {
  it("says how long and how much in one closed line, with the reasoning inside", () => {
    const { container } = render(
      <RunLine reasoning="Weighing the variance." durationSeconds={72} tokenUsage={usage} />
    );
    const fold = container.querySelector("details");
    expect(fold).not.toHaveAttribute("open");
    expect(fold?.querySelector("summary")).toHaveTextContent("Thought for 1 min 12 s · 43.4K tokens");
    expect(screen.getByText("Weighing the variance.")).toHaveClass("reasoning-trace-body");
    // The model that ran is told only to someone who asked.
    expect(screen.getByText("41,230 tokens in, 2,210 out · deepseek")).toBeInTheDocument();
  });

  it("still names the reasoning when nobody timed it", () => {
    render(<RunLine reasoning="Because." durationSeconds={null} tokenUsage={null} />);
    expect(screen.getByText("Thought process")).toBeInTheDocument();
  });

  it("is a plain line when there is nothing to open", () => {
    const { container } = render(<RunLine reasoning=" " durationSeconds={8} tokenUsage={null} />);
    expect(container.querySelector("details")).toBeNull();
    expect(screen.getByText("Thought for 8 s")).toBeInTheDocument();
  });

  it("is nothing at all when there is nothing to say", () => {
    const { container } = render(<RunLine reasoning="" durationSeconds={0} tokenUsage={null} />);
    expect(container).toBeEmptyDOMElement();
  });
});
