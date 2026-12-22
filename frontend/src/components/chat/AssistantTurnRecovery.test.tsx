import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { AssistantTurnRecovery } from "./AssistantTurnRecovery";

describe("AssistantTurnRecovery", () => {
  it("puts a failed answer's problem, what to do and two ways out in the answer's place", () => {
    const onRetry = vi.fn();
    const onEdit = vi.fn();
    render(
      <AssistantTurnRecovery
        status="failed"
        hasAnswer={false}
        errorReason="upstream 502: model connection closed"
        onRetry={onRetry}
        onEdit={onEdit}
      />
    );
    const problem = screen.getByRole("status");
    expect(problem).toHaveTextContent("Ultra couldn’t finish this answer");
    expect(problem).toHaveTextContent(
      "It stopped before it wrote anything. Try again, or change the question first."
    );
    // A chat opened a week later must not interrupt with an old failure.
    expect(problem).toHaveAttribute("aria-live", "polite");
    expect(screen.queryByRole("alert")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    fireEvent.click(screen.getByRole("button", { name: "Edit question" }));
    expect(onRetry).toHaveBeenCalledOnce();
    expect(onEdit).toHaveBeenCalledOnce();
  });

  it("blames the files, not the answer, when the files did not get through", () => {
    const onRetry = vi.fn();
    render(
      <AssistantTurnRecovery
        status="failed"
        hasAnswer={false}
        errorReason="disk full"
        uploadFailed
        onRetry={onRetry}
        onEdit={vi.fn()}
      />
    );
    const problem = screen.getByRole("status");
    expect(problem).toHaveTextContent("Couldn’t upload your files");
    expect(problem).toHaveTextContent("Your message was kept.");
    expect(problem).not.toHaveTextContent("answer");
    expect(screen.queryByText("disk full")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    expect(screen.getByText("disk full")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("does not promise files that a reload has taken", () => {
    render(
      <AssistantTurnRecovery
        status="failed"
        hasAnswer={false}
        uploadFailed
        filesGone
        onRetry={vi.fn()}
        onEdit={vi.fn()}
      />
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      "Your message was kept, but not the files. Attach them again, then try again."
    );
  });

  it("keeps the server's own words folded until someone asks", () => {
    render(
      <AssistantTurnRecovery
        status="failed"
        hasAnswer
        errorReason="upstream 502"
        onRetry={vi.fn()}
        onEdit={vi.fn()}
      />
    );
    expect(screen.getByRole("status")).toHaveTextContent("It stopped partway.");
    expect(screen.queryByText("upstream 502")).toBeNull();
    const details = screen.getByRole("button", { name: "Details" });
    expect(details).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(details);
    expect(screen.getByText("upstream 502")).toBeInTheDocument();
  });

  it("offers no Details when the server said nothing", () => {
    render(
      <AssistantTurnRecovery status="failed" hasAnswer={false} onRetry={vi.fn()} onEdit={vi.fn()} />
    );
    expect(screen.queryByRole("button", { name: "Details" })).toBeNull();
  });

  it("treats a stopped answer as a choice, not a failure", () => {
    const { container } = render(
      <AssistantTurnRecovery status="stopped" hasAnswer onRetry={vi.fn()} onEdit={vi.fn()} />
    );
    expect(screen.getByRole("status")).toHaveTextContent("You stopped this answer.");
    expect(screen.getByRole("status")).toHaveAttribute("aria-live", "polite");
    expect(container.querySelector("svg")).toBeNull();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Edit question" })).toBeInTheDocument();
  });
});
