import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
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
  listTrainingDomains: vi.fn(async () => ({ count: 0, domains: [] as object[] })),
  syncTrainingModel: vi.fn(),
  getTrainingJobProgress: vi.fn(),
});
const renderDashboard = (api: ReturnType<typeof fakeApi>, isAdmin = true) =>
  render(
    <TrainingDashboard
      apiClient={api as unknown as ApiClient}
      resources={[]}
      resourcesLoading={false}
      resourcesError={null}
      isAdmin={isAdmin}
      ownerScope="v1:account:a"
    />,
  );
const selectTab = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }), { button: 0 });
const elapse = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });

describe("training dashboard versions tab", () => {
  beforeEach(() => {
    // jsdom has no matchMedia; this is a window as wide as a desktop.
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: false,
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
    }));
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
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

  describe("with versions of its own", () => {
    const version = (version_id: string, versionStatus: string, extra: object = {}) => ({
      version_id,
      lineage_id: "shared",
      status: versionStatus,
      metrics: {},
      metadata: {},
      activated_at: null,
      created_at: "2026-11-13T12:00:00Z",
      updated_at: "2026-11-13T12:00:00Z",
      ...extra,
    });
    const withVersions = (currentStatus: () => object, versions: object[]) => ({
      ...fakeApi(currentStatus as () => ReturnType<typeof status>),
      listTrainingDomains: vi.fn(async () => ({ count: 1, domains: [{ domain_id: "ecology" }] })),
      listDomainLineages: vi.fn(async () => ({
        count: 1,
        lineages: [{ lineage_id: "shared", model_key: MODEL, scope: "shared" }],
      })),
      listLineageVersions: vi.fn(async () => ({ count: versions.length, versions })),
      rollbackTrainingModelVersion: vi.fn(),
      promoteTrainingModelVersion: vi.fn(),
      runTrainingBenchmark: vi.fn(),
    });
    const active = version("v2", "active", { activated_at: "2026-12-01T12:00:00Z" });

    it("shows a training run as progress, once, and offers nothing to press", async () => {
      const api = withVersions(
        () => ({
          ...status(50, job("train-1", "training.finetune", "running")),
          running_finetune: { job_id: "train-1", completed: 4, total: 20, map50: 0.6124 },
        }),
        [active],
      );
      renderDashboard(api);
      selectTab("Training & versions");
      const bar = await screen.findByRole("progressbar", { name: "Epoch 4 of 20" });
      expect(bar).toHaveAttribute("aria-valuenow", "4");
      expect(screen.getByText("Best mAP50 0.612")).toBeInTheDocument();
      expect(screen.getAllByText("Training a new version")).toHaveLength(1);
      expect(screen.queryByRole("button", { name: "Check reviews" })).not.toBeInTheDocument();
      expect(within(screen.getByRole("table")).getByText("In use since Dec 1")).toBeInTheDocument();
    });

    it("asks before it rolls back, returns the focus on Cancel and says a failure in plain words", async () => {
      const api = withVersions(() => status(3), [active, version("v1", "retired")]);
      api.rollbackTrainingModelVersion.mockRejectedValue(new Error("lease lost"));
      renderDashboard(api);
      selectTab("Training & versions");
      const rollBack = await screen.findByRole("button", { name: "Roll back" });
      rollBack.focus();
      fireEvent.click(rollBack);
      const dialog = await screen.findByRole("alertdialog", { name: "Go back to v1?" });
      expect(dialog).toHaveTextContent("It becomes the current version right away, and v2 is retired.");
      fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
      await waitFor(() => expect(rollBack).toHaveFocus());
      expect(api.rollbackTrainingModelVersion).not.toHaveBeenCalled();

      fireEvent.click(rollBack);
      fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Roll back" }));
      expect(api.rollbackTrainingModelVersion).toHaveBeenCalledWith("v2", { target_version_id: "v1" });
      expect(await screen.findByRole("alert")).toHaveTextContent("Ultra couldn’t roll back");
      expect(screen.queryByText("lease lost")).not.toBeInTheDocument();
    });

    it.each([
      ["candidate", "Start live trial"],
      ["canary", "Use it for everyone"],
    ])("says where a %s is promoted that it was measured on another PyTorch", async (stage, promote) => {
      let servingTorch = "2.12.1";
      const api = withVersions(
        () => ({
          ...status(50),
          gold: { freeze_state: "frozen", held_out_state: "populated", gold_set_version: 2 },
          canary: stage === "canary" ? { runs_observed: 20, min_soak_runs: 20, min_soak_hours: 0, soak_started_at: "2026-01-01T00:00:00Z" } : null,
          serving_torch: servingTorch,
        }),
        [
          version("v3", stage, {
            metrics: { eval: { runtime: { torch: "2.3.1+cu121", device: "NVIDIA H200", yolov5: "0123456789ab" } } },
            metadata: { guardrails: { passed: true, reasons: [] } },
          }),
          active,
        ],
      );
      renderDashboard(api);
      selectTab("Training & versions");
      expect(await screen.findByRole("button", { name: promote })).toBeEnabled();
      expect(screen.getByText(/ran on PyTorch 2\.3\.1, and live requests run on 2\.12\.1/)).toBeInTheDocument();

      servingTorch = "2.3.1";
      selectTab("Review");
      selectTab("Training & versions");
      await waitFor(() => expect(screen.queryByText(/ran on PyTorch/)).not.toBeInTheDocument());
      expect(screen.getByRole("button", { name: promote })).toBeInTheDocument();
    });

    it.each([
      ["Start live trial", /^An admin can try it on a small share of live requests/, "candidate", {}],
      ["Use it for everyone", "An admin can now switch everyone to it.", "canary", {}],
      [
        "Switch everyone anyway",
        /An admin can still switch everyone to it/,
        "canary",
        { gold: { freeze_state: "frozen", held_out_state: "pending_new_survey" } },
      ],
      ["Roll back", "Only an admin can roll back.", "retired", {}],
    ])("offers “%s” to an admin and tells others who decides", async (button, words, stage, extra) => {
      const versions = [version("v3", stage, { metadata: { guardrails: { passed: true, reasons: [] } } }), active];
      const canary = { runs_observed: 20, min_soak_runs: 20, min_soak_hours: 0, soak_started_at: "2026-01-01T00:00:00Z" };
      const now = () => ({ ...status(50), canary: stage === "canary" ? canary : null, ...extra });

      renderDashboard(withVersions(now, versions));
      selectTab("Training & versions");
      expect(await screen.findByRole("button", { name: button })).toBeEnabled();
      expect(screen.queryByText(words)).not.toBeInTheDocument();
      cleanup();

      renderDashboard(withVersions(now, versions), false);
      selectTab("Training & versions");
      expect(await screen.findByText(words)).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: button })).not.toBeInTheDocument();
    });

    it("compares a version in its live trial again when another one is in use by then", async () => {
      const api = withVersions(
        () => ({ ...status(50), active_model_version: "v2", canary: { runs_observed: 20, min_soak_runs: 20, min_soak_hours: 0, soak_started_at: "2026-01-01T00:00:00Z" } }),
        [version("v3", "canary", { metadata: { guardrails: { passed: true, reasons: [], baseline_version_id: "v1" } } }), active],
      );
      const model = { key: MODEL, default_config: { capabilities: ["BENCHMARK"] } };
      api.listTrainingModels.mockResolvedValue({ count: 1, models: [model as never] });
      renderDashboard(api);
      selectTab("Training & versions");
      fireEvent.click(await screen.findByRole("button", { name: "Compare versions" }));
      expect(api.runTrainingBenchmark).toHaveBeenCalledWith(MODEL, { mode: "promotion_packet", version_id: "v3" });
      expect(screen.queryByRole("button", { name: "Use it for everyone" })).not.toBeInTheDocument();
    });

    it("says where runs keep to the built-in model that new versions aren’t used yet", async () => {
      const passed = { metadata: { guardrails: { passed: true, reasons: [] } } };
      const builtIn = version("v0", "active", { metadata: { is_baked: true } });
      const unused = () => ({ ...status(50), serves_promoted_versions: false });
      const show = async (versions: object[], text: RegExp) => {
        renderDashboard(withVersions(unused, versions));
        selectTab("Training & versions");
        expect(await screen.findByText(text)).toBeInTheDocument();
        return within(screen.getByRole("table"));
      };

      await show([version("v3", "candidate", passed), builtIn], /so a live trial can’t start/);
      expect(screen.queryByRole("button", { name: "Start live trial" })).not.toBeInTheDocument();
      cleanup();

      const trial = await show([version("v3", "canary", passed), builtIn], /Detection still runs on the model/);
      expect(screen.getByRole("heading", { name: "The live trial is waiting" })).toBeInTheDocument();
      expect(trial.getByText("Trial waiting")).toBeInTheDocument();
      expect(trial.getByText("In use")).toBeInTheDocument();
      cleanup();

      const promoted = await show([active, { ...builtIn, status: "retired" }], /New versions aren’t used on this server/);
      expect(promoted.getByText("Not used yet")).toBeInTheDocument();
    });

    it("needs a reason to switch everyone without a check on a new survey", async () => {
      const guardrails = { passed: true, reasons: [], benchmarked_at: "2026-12-02T12:00:00Z" };
      const api = withVersions(
        () => ({
          ...status(50),
          gold: { freeze_state: "frozen", held_out_state: "pending_new_survey", gold_set_version: 2 },
          canary: {
            version_id: "v3",
            traffic_fraction: 0.1,
            runs_observed: 120,
            min_soak_runs: 100,
            min_soak_hours: 24,
            soak_started_at: "2026-01-01T00:00:00Z",
          },
        }),
        [version("v3", "canary", { metadata: { guardrails } }), active],
      );
      api.promoteTrainingModelVersion.mockResolvedValue({});
      renderDashboard(api);
      selectTab("Training & versions");
      expect(await screen.findByRole("progressbar", { name: "Trial runs" })).toHaveAttribute("aria-valuemax", "100");
      fireEvent.click(screen.getByRole("button", { name: "Switch everyone anyway" }));
      const dialog = await screen.findByRole("alertdialog");
      const confirm = within(dialog).getByRole("button", { name: "Switch everyone" });
      fireEvent.click(confirm);
      const reason = within(dialog).getByLabelText("Why you’re switching anyway");
      expect(within(dialog).getByRole("alert")).toHaveTextContent("Write a reason first.");
      expect(reason).toHaveFocus();
      expect(reason).toBeInvalid();
      expect(api.promoteTrainingModelVersion).not.toHaveBeenCalled();
      fireEvent.change(reason, { target: { value: "Approved after the field check" } });
      fireEvent.click(confirm);
      await waitFor(() =>
        expect(api.promoteTrainingModelVersion).toHaveBeenCalledWith("v3", {
          override_reason: "Approved after the field check",
        }),
      );
    });
  });
});
