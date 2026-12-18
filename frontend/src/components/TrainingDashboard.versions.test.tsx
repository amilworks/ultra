import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ApiClient } from "@/lib/api";
import { TrainingDashboard } from "./TrainingDashboard";

// Training & versions stays mounted while Review is shown: it must reload when
// the reviewer comes back, must not poll while hidden, and must still follow
// a check it started.
vi.mock("./training/ReviewWorkspace", () => ({
  ReviewWorkspace: () => <p>Review workspace</p>,
}));

const MODEL = "yolov5_rarespot";
const job = (job_id: string, job_type: string, status: string) => ({
  job_id,
  model_key: MODEL,
  job_type,
  status,
  error: "",
});
const status = (reviewed: number, review_job: ReturnType<typeof job> | null = null) => ({
  model_key: MODEL,
  dataset_name: "My reviews",
  reviewed_images: reviewed,
  unreviewed_images: 2,
  class_counts: {},
  per_class_new_objects: { prairie_dog: 0, burrow: 0 },
  unsupported_class_counts: {},
  retrain_gate: false,
  retrain_gate_reasons: [],
  retrain_gate_counts: {
    reviewed_images: reviewed,
    total_objects: 0,
    synced: false,
    compute_configured: true,
    gold_source_configured: true,
  },
  retrain_gate_thresholds: {
    min_reviewed: 50,
    min_new_objects: 200,
    min_per_class_objects: { prairie_dog: 20, burrow: 20 },
  },
  recent_events: [],
  review_job,
});
const fakeApi = (currentStatus: () => ReturnType<typeof status>) => ({
  listTrainingModels: vi.fn(async () => ({ count: 1, models: [{ key: MODEL, capabilities: ["SYNC", "FINETUNE"] }] })),
  getTrainingModelStatus: vi.fn(async () => currentStatus()),
  listTrainingRetrainRequests: vi.fn(async () => ({ count: 0, requests: [] })),
  listTrainingDomains: vi.fn(async () => ({ count: 0, domains: [] })),
  syncTrainingModel: vi.fn(),
  getTrainingJobProgress: vi.fn(),
});
const renderDashboard = (api: ReturnType<typeof fakeApi>) =>
  render(
    <TrainingDashboard
      apiClient={api as unknown as ApiClient}
      resources={[]}
      resourcesLoading={false}
      resourcesError={null}
      isAdmin={false}
      ownerScope="v1:account:a"
    />,
  );
const selectTab = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }), { button: 0 });
const elapse = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });

describe("training dashboard versions tab", () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it("reloads review readiness when the reviewer returns to Training & versions", async () => {
    let reviewed = 0;
    const api = fakeApi(() => status(reviewed));
    renderDashboard(api);
    selectTab("Training & versions");
    expect(await screen.findByText("0 complete · 2 unfinished")).toBeInTheDocument();
    selectTab("Review");
    reviewed = 3; // completed on the Review tab
    selectTab("Training & versions");
    expect(await screen.findByText("3 complete · 2 unfinished")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Check reviews" })).toBeInTheDocument();
    expect(api.getTrainingModelStatus).toHaveBeenCalledTimes(2);
    expect(api.getTrainingModelStatus).toHaveBeenLastCalledWith(MODEL, true);
  });

  it("neither polls nor refetches on visibility while Review is shown", async () => {
    vi.useFakeTimers();
    const api = fakeApi(() => status(3, job("train-1", "training.assemble", "running")));
    renderDashboard(api);
    selectTab("Training & versions");
    await elapse(100);
    await elapse(5_000);
    expect(api.getTrainingModelStatus).toHaveBeenCalledTimes(2);

    selectTab("Review");
    await elapse(30_000);
    act(() => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await elapse(100);
    expect(api.getTrainingModelStatus).toHaveBeenCalledTimes(2);
    expect(api.listTrainingModels).toHaveBeenCalledTimes(2);

    selectTab("Training & versions");
    await elapse(100);
    expect(api.getTrainingModelStatus).toHaveBeenCalledTimes(3);
    await elapse(5_000);
    expect(api.getTrainingModelStatus).toHaveBeenCalledTimes(4);
  });

  it("keeps following a review check it started while Review is shown", async () => {
    vi.useFakeTimers();
    const api = fakeApi(() => status(3));
    api.syncTrainingModel.mockResolvedValue(job("sync-1", "training.sync", "queued"));
    api.getTrainingJobProgress.mockResolvedValue(job("sync-1", "training.sync", "running"));
    renderDashboard(api);
    selectTab("Training & versions");
    await elapse(100);
    fireEvent.click(screen.getByRole("button", { name: "Check reviews" }));
    await elapse(100); // the check is dispatched and the page reloaded
    await elapse(100); // its first progress poll
    expect(api.syncTrainingModel).toHaveBeenCalledWith(MODEL, true);
    expect(api.getTrainingJobProgress).toHaveBeenCalledTimes(1);

    selectTab("Review");
    await elapse(6_000);
    expect(api.getTrainingJobProgress).toHaveBeenCalledTimes(4);
    expect(api.getTrainingJobProgress).toHaveBeenLastCalledWith("sync-1", MODEL);
  });
});
