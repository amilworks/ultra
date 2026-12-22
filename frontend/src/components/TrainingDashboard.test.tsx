import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useEffect, type ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ApiClient } from "@/lib/api";
import { TrainingDashboard } from "./TrainingDashboard";
import type { TrainingOperations as Operations } from "./training/TrainingOperations";

const operations = vi.hoisted(() => ({ mounts: 0, unmounts: 0 }));
const loadTrainingSnapshot = vi.hoisted(() => vi.fn());

vi.mock("@/features/training/client", () => ({ loadTrainingSnapshot }));
vi.mock("./training/ReviewWorkspace", () => ({
  ReviewWorkspace: () => <p>Review workspace</p>,
}));
// The real view, with its mounts counted.
vi.mock("./training/TrainingOperations", async (importOriginal) => {
  const { TrainingOperations } = await importOriginal<{ TrainingOperations: typeof Operations }>();
  return {
    TrainingOperations: (props: ComponentProps<typeof Operations>) => {
      useEffect(() => {
        operations.mounts += 1;
        return () => {
          operations.unmounts += 1;
        };
      }, []);
      return (
        <>
          <p>Training operations</p>
          <TrainingOperations {...props} />
        </>
      );
    },
  };
});

const NOW = "2026-08-22T16:00:00Z";

const failedCandidateSnapshot = {
  models: [
    {
      key: "yolov5_rarespot",
      name: "Prairie YOLO",
      framework: "yolov5",
      task_type: "object_detection",
      description: "Prairie detector",
      supports_training: true,
      supports_finetune: true,
      supports_inference: true,
      dimensions: ["image"],
      default_config: {
        training_state: "configured",
        capabilities: ["BENCHMARK"],
      },
    },
  ],
  model: {
    key: "yolov5_rarespot",
    name: "Prairie YOLO",
    framework: "yolov5",
    task_type: "object_detection",
    description: "Prairie detector",
    supports_training: true,
    supports_finetune: true,
    supports_inference: true,
    dimensions: ["image"],
    default_config: {
      training_state: "configured",
      capabilities: ["BENCHMARK"],
    },
  },
  status: {
    model_key: "yolov5_rarespot",
    dataset_name: "Prairie_Dog_Active_Learning",
    model_health: "watch",
    reviewed_images: 1_240,
    unreviewed_images: 370,
    class_counts: {},
    unsupported_class_counts: {},
    detection_counts: {},
    latest_metrics: {},
    benchmark_baseline: {},
    benchmark_latest_candidate: {},
    benchmark_ready: true,
    canonical_benchmark_ready: true,
    promotion_benchmark_ready: false,
    retrain_gate: false,
    retrain_gate_reasons: [],
    retrain_gate_counts: {},
    gold: {
      gold_set_id: "gold-1",
      gold_set_version: 1,
      content_hash: "gold-hash",
      freeze_state: "frozen",
      held_out_state: "pending_new_survey",
    },
  },
  lineage: null,
  versions: [
    {
      version_id: "version_candidate",
      lineage_id: "lineage_prairie",
      status: "candidate",
      metrics: {},
      metadata: {
        guardrails: {
          passed: false,
          reasons: ["Prairie-dog recall is below the floor."],
          benchmarked_at: NOW,
          gold_set_content_hash: "gold-hash",
          clauses: [
            {
              clause_key: "class_recall_abs",
              metric_path: "per_class.prairie_dog.recall_at_op",
              comparator: "abs_floor",
              value: 0.5,
              candidate_value: 0.41,
              baseline_value: 0.52,
              outcome: "failed",
              reason: "Prairie-dog recall is below the floor.",
            },
          ],
        },
      },
      created_at: NOW,
      updated_at: NOW,
    },
    {
      version_id: "version_active",
      lineage_id: "lineage_prairie",
      status: "active",
      metrics: {},
      metadata: {},
      created_at: NOW,
      updated_at: NOW,
    },
  ],
  retrainRequests: [],
};

const renderDashboard = (apiClient: object = {}) =>
  render(
    <TrainingDashboard
      apiClient={apiClient as ApiClient}
      resources={[]}
      resourcesLoading={false}
      resourcesError={null}
      isAdmin={false}
      ownerScope="v1:account:a"
    />,
  );
const selectTab = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }), { button: 0 });

describe("training dashboard", () => {
  beforeEach(() => {
    // jsdom has no matchMedia; this is a window as wide as a desktop.
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: false,
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
    }));
    window.localStorage.clear();
    operations.mounts = 0;
    operations.unmounts = 0;
    loadTrainingSnapshot.mockReset();
    loadTrainingSnapshot.mockResolvedValue(failedCandidateSnapshot);
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });
  it("mounts Training & versions on first visit and keeps it across tab switches", () => {
    renderDashboard();
    // The document's one h1 belongs to the app; a screen's name is an h2 in the title style.
    expect(screen.getByRole("heading", { level: 1, name: "Training" })).toHaveClass("text-title");
    expect(screen.getByText("RareSpot · prairie dogs & burrows")).toBeInTheDocument();
    expect(operations.mounts).toBe(0);
    selectTab("Training & versions");
    expect(screen.getByText("Training operations")).toBeVisible();
    selectTab("Review");
    selectTab("Training & versions");
    selectTab("Review");
    // The last-visit digest is written on unmount; a tab round trip must not
    // count as leaving the Training panel.
    expect(operations).toEqual({ mounts: 1, unmounts: 0 });
    expect(screen.getByText("Review workspace")).toBeInTheDocument();
  });

  it("announces a failed benchmark action and preserves the initiating focus", async () => {
    let fail: (cause: Error) => void = () => {};
    const runTrainingBenchmark = vi.fn(() => new Promise((_resolve, reject) => (fail = reject)));
    renderDashboard({ runTrainingBenchmark });
    selectTab("Training & versions");

    const rerun = await screen.findByRole("button", { name: "Compare again" });
    rerun.focus();
    fireEvent.click(rerun);
    expect(runTrainingBenchmark).toHaveBeenCalledWith("yolov5_rarespot", {
      mode: "promotion_packet",
      version_id: "version_candidate",
    });
    expect(rerun).toBeDisabled();
    // A browser takes the focus from a button that goes off. jsdom leaves it there, so this does it.
    const tab = screen.getByRole("tab", { name: "Training & versions" });
    tab.focus();
    tab.blur();
    expect(document.body).toHaveFocus();
    fail(new Error("Benchmark service unavailable."));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Ultra couldn’t compare the versions");
    await waitFor(() => expect(rerun).toHaveFocus());
    expect(rerun).toBeEnabled();
    fireEvent.click(within(alert).getByRole("button", { name: "Details" }));
    expect(alert).toHaveTextContent("Benchmark service unavailable.");
  });

  it("leaves the focus alone after a failure when it has moved on", async () => {
    let fail: (cause: Error) => void = () => {};
    renderDashboard({ runTrainingBenchmark: () => new Promise((_resolve, reject) => (fail = reject)) });
    selectTab("Training & versions");
    const rerun = await screen.findByRole("button", { name: "Compare again" });
    rerun.focus();
    fireEvent.click(rerun);
    const review = screen.getByRole("tab", { name: "Review" });
    review.focus();
    fail(new Error("Benchmark service unavailable."));
    await screen.findByRole("alert", { hidden: true });
    expect(review).toHaveFocus();
  });

  it("goes to the next step after an action that worked, unless the focus has moved on", async () => {
    let work: () => void = () => {};
    renderDashboard({ runTrainingBenchmark: () => new Promise<void>((resolve) => (work = resolve)) });
    selectTab("Training & versions");
    const rerun = await screen.findByRole("button", { name: "Compare again" });
    fireEvent.click(rerun);
    const review = screen.getByRole("tab", { name: "Review" });
    review.focus();
    work();
    await waitFor(() => expect(rerun).toBeEnabled());
    expect(review).toHaveFocus();

    fireEvent.click(rerun);
    review.blur();
    work();
    await waitFor(() => expect(rerun).toBeEnabled());
    expect(document.activeElement).toContainElement(rerun);
  });

  it("gives the focus back to the button behind a confirmation when the action fails", async () => {
    let fail: (cause: Error) => void = () => {};
    const rejectModelVersion = vi.fn(() => new Promise((_resolve, reject) => (fail = reject)));
    renderDashboard({ rejectModelVersion });
    selectTab("Training & versions");
    const setAside = await screen.findByRole("button", { name: "Set this version aside" });
    setAside.focus();
    fireEvent.click(setAside);
    fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Set aside" }));
    expect(rejectModelVersion).toHaveBeenCalledWith("version_candidate", undefined);
    await waitFor(() => expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument());
    expect(setAside).toBeDisabled();
    fail(new Error("Request timed out."));
    expect(await screen.findByRole("alert")).toHaveTextContent("Ultra couldn’t set this version aside");
    await waitFor(() => expect(setAside).toHaveFocus());
  });
});
