import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ChatRunSteps } from "./ChatRunSteps";
import type { RunEvent } from "@/types";

const reasoning = (text: string, status: string, sequence: number): RunEvent => ({
  event_type: "trace.reasoning.delta",
  payload: { event_kind: "trace.reasoning.delta", text, status, sequence },
});

const toolCall = (tool: string, sequence: number, status = "started"): RunEvent => ({
  event_type: "tool_call.started",
  payload: {
    event_kind: "tool_call.started",
    message: `${tool} started`,
    status,
    tool_name: tool,
    tool_call_id: `call-${tool}-${sequence}`,
    sequence,
  },
});

describe("ChatRunSteps", () => {
  it("shows a calm humanized status line, with no 'Steps:' prefix or raw tool ids", () => {
    render(
      <ChatRunSteps
        runEvents={[reasoning("done", "completed", 1), toolCall("execute", 2)]}
        progressEvents={[]}
        isStreaming
        statusText="Working through your request"
      />
    );

    expect(screen.getByTestId("chat-run-steps")).toBeInTheDocument();
    // Humanized active label drives the calm line.
    expect(screen.getByText("Running code")).toBeInTheDocument();
    // No developer-y chrome.
    expect(screen.queryByText(/Steps:/)).not.toBeInTheDocument();
    expect(screen.queryByText("execute started")).not.toBeInTheDocument();
    expect(screen.queryByText("Execute")).not.toBeInTheDocument();
  });

  it("keeps steps collapsed until opened, then reveals humanized steps and the reasoning trace", () => {
    // In production the reasoning deltas are pre-coalesced into a single accumulating event before
    // reaching ChatRunSteps (appendRunEventCoalescing), so the "Thinking" step carries the full trace.
    const runEvents = [
      reasoning("Weighing the variance. Settled on an approach.", "completed", 1),
      toolCall("execute", 2),
    ];
    render(
      <ChatRunSteps runEvents={runEvents} progressEvents={[]} isStreaming statusText={null} />
    );

    // Collapsed: neither the list nor the reasoning trace is shown.
    expect(screen.queryByText("Thinking")).not.toBeInTheDocument();
    expect(screen.queryByText(/Weighing the variance/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByText("Running code"));

    // Expanded: humanized steps appear AND the reasoning chain-of-thought is now revealed.
    expect(screen.getByText("Thinking")).toBeInTheDocument();
    expect(screen.getAllByText("Running code").length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText("Weighing the variance. Settled on an approach.")
    ).toBeInTheDocument();
  });

  it("states every step's state in a word, and offers no second Stop", () => {
    render(
      <ChatRunSteps
        runEvents={[
          toolCall("ls", 1, "completed"),
          toolCall("read_file", 2, "failed"),
          toolCall("execute", 3),
        ]}
        progressEvents={[]}
        isStreaming
        statusText={null}
      />
    );
    fireEvent.click(screen.getByRole("button", { name: "Running code" }));
    const steps = screen.getAllByRole("listitem");
    expect(steps.map((step) => step.getAttribute("data-status"))).toEqual([
      "completed",
      "failed",
      "running",
    ]);
    // Never by colour alone.
    expect(steps[0]).toHaveTextContent("Done");
    expect(steps[1]).toHaveTextContent("Failed");
    expect(steps[2]).toHaveTextContent("Running");
    // Stopping is the composer's, in one place.
    expect(screen.queryByRole("button", { name: /stop/i })).toBeNull();
    expect(screen.getAllByRole("button")).toHaveLength(1);
  });

  it("is a line with nothing to open before the first step", () => {
    render(<ChatRunSteps runEvents={[]} progressEvents={[]} isStreaming statusText="Working" />);
    expect(screen.getByText("Working")).toBeInTheDocument();
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("collapses repeated identical tool steps into one calm line", () => {
    const runEvents = [toolCall("ls", 1), toolCall("ls", 2), reasoning("t", "completed", 3)];
    render(
      <ChatRunSteps runEvents={runEvents} progressEvents={[]} isStreaming statusText={null} />
    );

    fireEvent.click(screen.getByText("Looking through files"));

    // One in the trigger + exactly one in the de-duplicated list = 2 (not 3).
    expect(screen.getAllByText("Looking through files").length).toBe(2);
  });
});
