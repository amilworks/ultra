import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { TrainingModelStatus } from "@/types";
import { ReviewReadiness } from "./ReviewReadiness";

afterEach(cleanup);

const reviewStatus = (overrides = {}) =>
  ({
    reviewed_images: 50,
    unreviewed_images: 4,
    per_class_new_objects: { burrow: 100, prairie_dog: 100 },
    retrain_gate_thresholds: {
      min_reviewed: 50,
      min_new_objects: 200,
      min_per_class_objects: { burrow: 20, prairie_dog: 20 },
    },
    retrain_gate_counts: {
      reviewed_images: 50,
      total_objects: 200,
      synced: true,
      compute_configured: true,
      baseline_passed: true,
      independent_groups: 3,
    },
    gold: { freeze_state: "frozen" },
    retrain_gate: true,
    ...overrides,
  }) as unknown as TrainingModelStatus;

describe("updating RareSpot", () => {
  it("requires a check on the selected pool before a user can launch training", () => {
    const props = {
      busy: false,
      reviewing: false,
      releaseInProgress: false,
      onCheck: vi.fn(),
      onBaseline: vi.fn(),
      onFreeze: vi.fn(),
      onTrain: vi.fn(),
    };
    const view = render(
      <ReviewReadiness
        {...props}
        status={reviewStatus({ retrain_gate: false, retrain_gate_counts: { synced: false } })}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Check reviews" }));
    expect(props.onCheck).toHaveBeenCalledOnce();
    expect(props.onTrain).not.toHaveBeenCalled();
    view.rerender(<ReviewReadiness {...props} status={reviewStatus()} />);
    expect(screen.getByText("50 complete · 4 unfinished")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Train a new version" }));
    expect(props.onTrain).toHaveBeenCalledOnce();
    view.rerender(<ReviewReadiness {...props} releaseInProgress status={reviewStatus()} />);
    expect(screen.queryByRole("button", { name: "Train a new version" })).toBeNull();
  });
  it("names missing prerequisites without presenting a release or freeze action", () => {
    const props = {
      busy: false,
      reviewing: false,
      releaseInProgress: false,
      onCheck: vi.fn(),
      onBaseline: vi.fn(),
      onFreeze: vi.fn(),
      onTrain: vi.fn(),
    };
    render(
      <ReviewReadiness
        {...props}
        status={reviewStatus({
          gold: { freeze_state: "blocked" },
          retrain_gate: false,
          retrain_gate_counts: { synced: true, independent_groups: 2, reviewed_images: 50, total_objects: 200 },
        })}
      />,
    );
    expect(screen.getByText(/independent test survey and a training GPU/)).toBeInTheDocument();
    expect(screen.queryByRole("button")).toBeNull();
  });
});
