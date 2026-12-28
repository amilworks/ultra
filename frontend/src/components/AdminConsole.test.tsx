import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState, type ComponentProps } from "react";
import { describe, expect, it, vi } from "vitest";

import { AdminConsole } from "./AdminConsole";
import type {
  AdminIssueRecord,
  AdminOrganization,
  AdminOverviewResponse,
  AdminRunRecord,
  AdminUserSummary,
  RunEvent,
} from "../types";

class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}

globalThis.ResizeObserver = ResizeObserverMock as typeof ResizeObserver;

if (!HTMLElement.prototype.hasPointerCapture) {
  Object.defineProperty(HTMLElement.prototype, "hasPointerCapture", {
    configurable: true,
    value: () => false,
  });
}

if (!HTMLElement.prototype.setPointerCapture) {
  Object.defineProperty(HTMLElement.prototype, "setPointerCapture", {
    configurable: true,
    value: () => undefined,
  });
}

if (!HTMLElement.prototype.releasePointerCapture) {
  Object.defineProperty(HTMLElement.prototype, "releasePointerCapture", {
    configurable: true,
    value: () => undefined,
  });
}

if (!HTMLElement.prototype.scrollIntoView) {
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
    configurable: true,
    value: () => undefined,
  });
}

if (!window.matchMedia) {
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: () => ({ matches: false, addEventListener: () => undefined, removeEventListener: () => undefined }),
  });
}

const emptyOverview: AdminOverviewResponse = {
  generated_at: "2026-06-01T00:00:00Z",
  runtime: {
    app_version: "test-version",
    store_backend: "memory",
    dispatch_mode: "nats_jetstream",
    job_transport: "nats_jetstream",
    event_transport: "nats_jetstream_to_local_fanout",
    nats_configured: true,
    nats_stream: "ULTRA_RUNS",
    nats_jobs_subject: "ultra.runs.jobs",
    nats_events_subject: "ultra.runs.events",
    nats_cancel_subject: "ultra.runs.cancel",
    nats_event_consumer: "ultra-control-event-ingest",
    artifact_root: "data/artifacts",
    upload_root: "data/uploads",
    run_recovery_enabled: true,
    run_recovery_interval_seconds: 30,
    run_recovery_batch_limit: 1000,
  },
  queue: {
    available: true,
    mode: "nats_jetstream",
    stream: "ULTRA_RUNS",
    stream_subjects: ["ultra.runs.jobs", "ultra.runs.events", "ultra.runs.cancel"],
    stream_messages: 42,
    stream_bytes: 4096,
    first_sequence: 1,
    last_sequence: 42,
    consumer_count: 2,
    consumers: [
      {
        name: "ultra-deepagents-worker",
        role: "deepagents",
        subject: "ultra.runs.jobs",
        active: true,
        ack_wait_seconds: 600,
        max_deliver: 5,
        pending_messages: 3,
        in_flight_messages: 1,
        redelivered_messages: 2,
        waiting_pull_requests: 1,
      },
    ],
  },
  database: {
    available: true,
    pool: {
      max_conns: 8,
      total_conns: 2,
      acquired_conns: 1,
      idle_conns: 1,
      constructing_conns: 0,
      acquire_count: 100,
      empty_acquire_count: 0,
      canceled_acquire_count: 0,
      new_conns_count: 2,
      max_lifetime_destroy_count: 0,
      max_idle_destroy_count: 0,
      acquire_duration_seconds: 0.12,
      empty_acquire_wait_seconds: 0,
      saturation: 0.125,
      wait_ratio: 0,
    },
    top_queries: [],
  },
  kpis: {
    total_users: 1,
    active_users_24h: 1,
    total_conversations: 1,
    conversations_started_24h: 1,
    total_messages: 0,
    messages_last_24h: 0,
    user_messages_last_24h: 0,
    assistant_messages_last_24h: 0,
    total_runs: 1,
    runs_last_24h: 1,
    success_rate_last_24h: 0,
    running_runs: 1,
    stale_running_runs: 1,
    failed_runs_24h: 0,
    total_uploads: 0,
    soft_deleted_uploads: 0,
    total_storage_bytes: 0,
    avg_messages_per_conversation: 0,
  },
  activity: [],
  usage_last_24h: [],
  tool_usage_7d: [],
  workers: [],
  top_users: [],
  resource_projects: [],
  recent_issues: [],
};

const openUsersManagement = (): void => {
  fireEvent.mouseDown(screen.getByRole("tab", { name: /Users/i }));
};

const openOperations = (): void => {
  fireEvent.mouseDown(screen.getByRole("tab", { name: /Operations/i }));
};

const chooseSelectOption = async (name: string, optionName: string): Promise<void> => {
  fireEvent.pointerDown(screen.getByRole("combobox", { name }), {
    button: 0,
    ctrlKey: false,
    pointerId: 1,
    pointerType: "mouse",
  });
  fireEvent.click(await screen.findByRole("option", { name: optionName }));
};

const staleRun: AdminRunRecord = {
  run_id: "run_stale",
  user_id: "local-user",
  conversation_id: "thread_stale",
  goal: "Train a UNet model and return weights",
  status: "running",
  created_at: "2026-06-01T00:00:00Z",
  updated_at: "2026-06-01T00:10:00Z",
  duration_seconds: null,
  tool_names: ["execute"],
  last_event_kind: "run.heartbeat",
  last_event_at: "2026-06-01T00:10:00Z",
  last_event_sequence: 42,
  last_activity_age_seconds: 1210,
  event_count: 42,
  message_delta_count: 1,
  tool_call_count: 1,
  artifact_count: 1,
  heartbeat_count: 1,
  last_tool_name: "execute",
  last_tool_at: "2026-06-01T00:09:30Z",
  first_delta_latency_seconds: 15,
  first_tool_latency_seconds: 9,
  first_artifact_latency_seconds: 22,
  lease_worker_id: "ultra-deepagents-worker",
  lease_expires_at: "2026-06-01T00:05:00Z",
  lease_active: false,
  lease_expired: true,
  lease_seconds_remaining: 0,
  lease_last_renewed_at: "2026-06-01T00:00:00Z",
  lease_last_renewed_age_seconds: 1800,
  stale: true,
  stale_reason: "No worker event for 20.2m; latest event was run.heartbeat.",
};
const staleRunEvents: RunEvent[] = [
  {
    event_type: "tool_call.started",
    ts: "2026-06-01T00:09:30Z",
    payload: {
      sequence: 41,
      tool_name: "execute",
      message: "Execute training script",
    },
  },
  {
    event_type: "run.heartbeat",
    ts: "2026-06-01T00:10:00Z",
    payload: {
      sequence: 42,
      stage: "silent_compute",
    },
  },
];

const activity: AdminOverviewResponse["activity"] = [
  {
    label: "Daily",
    window: "24h",
    messages: 12,
    user_messages: 7,
    assistant_messages: 5,
    tool_calls: 9,
    active_users: 3,
    runs: 4,
    failed_runs: 1,
    artifacts: 2,
  },
  {
    label: "Weekly",
    window: "7d",
    messages: 40,
    user_messages: 21,
    assistant_messages: 19,
    tool_calls: 33,
    active_users: 8,
    runs: 12,
    failed_runs: 2,
    artifacts: 7,
  },
  {
    label: "Monthly",
    window: "30d",
    messages: 120,
    user_messages: 64,
    assistant_messages: 56,
    tool_calls: 95,
    active_users: 19,
    runs: 44,
    failed_runs: 5,
    artifacts: 31,
  },
  {
    label: "Total",
    window: "all",
    messages: 180,
    user_messages: 96,
    assistant_messages: 84,
    tool_calls: 140,
    active_users: 24,
    runs: 70,
    failed_runs: 9,
    artifacts: 48,
  },
];

const workers: AdminOverviewResponse["workers"] = [
  {
    worker_id: "worker-card-only",
    worker_kind: "deepagents",
    status: "busy",
    current_run_id: "run_active",
    hostname: "host",
    version: "0.1.0",
    started_at: "2026-06-01T00:00:00Z",
    last_heartbeat_at: "2026-06-01T00:02:00Z",
    updated_at: "2026-06-01T00:02:00Z",
    heartbeat_age_seconds: 12,
    active: true,
    stale: false,
    metadata: { active_tasks: 1 },
  },
];

const makeUser = (overrides: Partial<AdminUserSummary> = {}): AdminUserSummary => ({
  user_id: "user_existing",
  email: "existing@example.org",
  display_name: "Existing Researcher",
  role: "researcher",
  status: "active",
  org_id: "local-org",
  conversations: 2,
  messages: 12,
  runs_total: 3,
  runs_running: 0,
  runs_failed: 1,
  runs_succeeded: 2,
  uploads: 1,
  storage_bytes: 2048,
  last_activity_at: "2026-06-01T00:00:00Z",
  ...overrides,
});

const makeOrganization = (org_id: string, name: string): AdminOrganization => ({
  org_id,
  name,
  status: "active",
  created_at: "2026-06-01T00:00:00Z",
  updated_at: "2026-06-01T00:00:00Z",
  metadata: {},
});

type ConsoleProps = ComponentProps<typeof AdminConsole>;

const baseProps = (): ConsoleProps => ({
  overview: emptyOverview,
  metrics: null,
  loadingMetrics: false,
  metricsRangeDays: 90,
  onMetricsRangeDaysChange: vi.fn(),
  organizations: [],
  users: [],
  userCount: 0,
  everyone: null,
  runs: [],
  issues: [],
  loadingOverview: false,
  loadingOrganizations: false,
  loadingUsers: false,
  loadingRuns: false,
  loadingIssues: false,
  loadErrors: {},
  actionError: null,
  runCancellingById: {},
  deletingConversationKey: null,
  activeRunEventRunId: null,
  runEventsById: {},
  runEventsLoadingById: {},
  runStatusFilter: "running",
  runQuery: "",
  userQuery: "",
  onRunStatusFilterChange: vi.fn(),
  onRunQueryChange: vi.fn(),
  onUserQueryChange: vi.fn(),
  onRefreshAll: vi.fn(),
  onCreateOrganization: vi.fn(),
  onCreateUser: vi.fn(),
  onDeleteUser: vi.fn(),
  onCancelRun: vi.fn(),
  onDeleteConversation: vi.fn(),
  onInspectRunEvents: vi.fn(),
});

/** The accounts as the server sends them when nobody is searching. */
const everyoneIs = (users: AdminUserSummary[], count = users.length): Partial<ConsoleProps> => ({
  users,
  userCount: count,
  everyone: { count, users },
});

const renderConsole = (overrides: Partial<ConsoleProps> = {}) =>
  render(<AdminConsole {...baseProps()} {...overrides} />);

/** A browser takes the focus from a button that goes off. jsdom leaves it there, so this does it. */
const loseFocusIn = (dialog: HTMLElement): void => {
  dialog.focus();
  expect(dialog).toHaveFocus();
};
const loseFocus = (): void => {
  const elsewhere = document.body.appendChild(document.createElement("button"));
  elsewhere.focus();
  elsewhere.remove();
  expect(document.body).toHaveFocus();
};

const cardNamed = (name: string): HTMLElement => {
  const card = screen.getByRole("heading", { name }).closest<HTMLElement>("[data-slot='card']");
  if (!card) {
    throw new Error(`No card named ${name}`);
  }
  return card;
};

const figure = (label: string): string | null | undefined =>
  screen.getByText(label, { selector: "[data-slot='stat'] dt" }).nextElementSibling?.textContent;

/** The value under a small fact's name. */
const fact = (within_: HTMLElement, label: string): string | null | undefined =>
  within(within_).getByText(label).nextElementSibling?.textContent;

describe("AdminConsole", () => {
  it("names the screen once and keeps the period on the page it belongs to", () => {
    renderConsole();

    expect(screen.getByRole("heading", { level: 1, name: "Admin" })).toBeInTheDocument();
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual([
      "Platform value",
      "Operations",
      "Users",
    ]);
    const period = screen.getByRole("combobox", { name: "Period" });
    expect(period).toHaveTextContent("Last 90 days");
    // The page scrolls under the header of a phone, and the focus ring needs room there.
    expect(period.closest("section")).toHaveClass("overflow-y-auto", "scroll-py-2");
    openOperations();
    expect(screen.queryByRole("combobox", { name: "Period" })).not.toBeInTheDocument();
  });

  it("has one refresh for the whole console, which holds still while it works", () => {
    const onRefreshAll = vi.fn();
    const { rerender } = renderConsole({ onRefreshAll });

    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(onRefreshAll).toHaveBeenCalledTimes(1);
    openUsersManagement();
    expect(screen.getAllByRole("button", { name: /refresh/i })).toHaveLength(1);

    rerender(<AdminConsole {...baseProps()} onRefreshAll={onRefreshAll} loadingUsers />);
    const refresh = screen.getByRole("button", { name: "Refresh" });
    expect(refresh).toHaveAttribute("aria-disabled", "true");
    expect(refresh).not.toBeDisabled();
    fireEvent.click(refresh);
    expect(onRefreshAll).toHaveBeenCalledTimes(1);
  });

  it("uses shadcn selects instead of native browser dropdowns", () => {
    for (const file of ["AdminConsole.tsx", "AdminOperations.tsx", "AdminUsers.tsx"]) {
      const source = readFileSync(resolve(process.cwd(), "src/components", file), "utf8");

      expect(source, file).not.toMatch(/<select\b/);
      expect(source, file).toMatch(/<SelectTrigger/);
    }
  });

  it("says that nothing runs the jobs when there is no NATS", () => {
    renderConsole({
      overview: { ...emptyOverview, runtime: { ...emptyOverview.runtime, nats_configured: false } },
    });
    openOperations();

    expect(within(cardNamed("Runtime")).getByText("In memory, no workers")).toBeInTheDocument();
  });

  it("surfaces stale worker-event diagnostics for long autonomous runs", () => {
    const onInspectRunEvents = vi.fn();
    const onRequeueRun = vi.fn();
    const onCancelRun = vi.fn();

    renderConsole({
      runs: [staleRun],
      activeRunEventRunId: "run_stale",
      runEventsById: { run_stale: staleRunEvents },
      onInspectRunEvents,
      onRequeueRun,
      onCancelRun,
    });
    openOperations();

    const staleRuns = screen.getByText("Stale runs").closest<HTMLElement>("[data-slot='stat']");
    expect(within(staleRuns as HTMLElement).getByText("1")).toBeInTheDocument();

    const runtime = cardNamed("Runtime");
    expect(within(runtime).getByText("NATS JetStream")).toBeInTheDocument();
    expect(fact(runtime, "Recovery")).toBe("Every 30 s");
    expect(fact(runtime, "Jobs")).toBe("ultra.runs.jobs");

    const queue = cardNamed("Queue");
    expect(fact(queue, "Stream")).toBe("ULTRA_RUNS");
    const consumer = within(queue).getByRole("row", { name: /ultra-deepagents-worker/ });
    const cells = within(consumer).getAllByRole("cell").map((cell) => cell.textContent);
    expect(cells.slice(1)).toEqual(["3", "1", "2", "Active"]);
    expect(cells[0]).toContain("3 pending, 1 in flight, 2 redelivered");

    const runs = cardNamed("Runs");
    expect(within(runs).getByText("Running, stale")).toHaveAttribute("data-tone", "warn");
    expect(
      within(runs).getByText("No worker event for 20.2m; latest event was run.heartbeat.")
    ).toBeInTheDocument();
    expect(fact(runs, "Last event")).toBe("run.heartbeat #42");
    expect(fact(runs, "Silent for")).toBe("20.2 min");
    expect(fact(runs, "Events so far")).toBe("1 delta · 1 tool · 1 artifact · 1 heartbeat");
    expect(fact(runs, "Lease")).toBe("Expired · ultra-deepagents-worker");
    expect(fact(runs, "Last tool")).toBe("execute");

    const timeline = within(runs).getByRole("list");
    expect(within(timeline).getByText("tool_call.started #41")).toBeInTheDocument();
    expect(within(timeline).getByText("run.heartbeat #42")).toBeInTheDocument();
    expect(within(timeline).getByText("Execute training script")).toBeInTheDocument();

    const opener = within(runs).getByRole("button", { name: /Train a UNet model/ });
    expect(opener).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(opener);
    expect(onInspectRunEvents).toHaveBeenCalledTimes(1);
    expect(onInspectRunEvents).toHaveBeenCalledWith("run_stale");
    fireEvent.click(screen.getByRole("button", { name: "Requeue run" }));
    expect(onRequeueRun).toHaveBeenCalledWith("run_stale");
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }));
    expect(onCancelRun).toHaveBeenCalledWith("run_stale");
  });

  it("offers a run only what can be done to it", () => {
    renderConsole({
      runs: [{ ...staleRun, status: "succeeded", stale: false, stale_reason: null }],
      activeRunEventRunId: "run_stale",
      onRequeueRun: vi.fn(),
    });
    openOperations();

    expect(screen.queryByRole("button", { name: "Requeue run" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Cancel run" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete chat" })).toBeInTheDocument();
    expect(screen.getByText("Succeeded")).toHaveAttribute("data-tone", "quiet");
  });

  it("asks before it deletes someone's chat, and says that it stays deleted", async () => {
    const onDeleteConversation = vi.fn();
    renderConsole({ runs: [staleRun], activeRunEventRunId: "run_stale", onDeleteConversation });
    openOperations();

    const opener = screen.getByRole("button", { name: "Delete chat" });
    fireEvent.click(opener);
    const question = screen.getByRole("alertdialog", { name: "Delete this chat?" });
    expect(question).toHaveTextContent("You can’t undo this.");
    expect(onDeleteConversation).not.toHaveBeenCalled();

    fireEvent.click(within(question).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(opener).toHaveFocus());
    expect(onDeleteConversation).not.toHaveBeenCalled();

    fireEvent.click(opener);
    fireEvent.click(
      within(screen.getByRole("alertdialog")).getByRole("button", { name: "Delete chat" })
    );
    expect(onDeleteConversation).toHaveBeenCalledWith("thread_stale", "local-user");
  });

  it("replaces the worker liveness card with periodized activity metrics", () => {
    renderConsole({ overview: { ...emptyOverview, activity, workers } });
    openOperations();

    const card = cardNamed("Activity");
    expect(
      within(card)
        .getAllByRole("columnheader")
        .map((head) => head.textContent)
    ).toEqual(["Counted", "24 h", "7 days", "30 days", "All time"]);
    const row = (name: string): Array<string | null> =>
      within(within(card).getByRole("rowheader", { name }).closest("tr") as HTMLElement)
        .getAllByRole("cell")
        .map((cell) => cell.textContent);
    expect(row("Messages")).toEqual(["12", "40", "120", "180"]);
    expect(row("Tool calls")).toEqual(["9", "33", "95", "140"]);
    expect(row("Active users")).toEqual(["3", "8", "19", "24"]);
    expect(row("Artifacts")).toEqual(["2", "7", "31", "48"]);
    expect(screen.queryByText("worker-card-only")).not.toBeInTheDocument();
  });

  it("folds idle consumers away but never one that needs a look", () => {
    const [consumer] = emptyOverview.queue.consumers ?? [];
    const idle = Array.from({ length: 10 }, (_, index) => ({
      ...consumer,
      name: `idle-${index}`,
      pending_messages: 0,
      in_flight_messages: 0,
      redelivered_messages: 0,
    }));
    const missing = { ...consumer, name: "gone", active: false, error: "nats: consumer not found" };
    renderConsole({
      overview: { ...emptyOverview, queue: { ...emptyOverview.queue, consumers: [...idle, missing] } },
    });
    openOperations();

    const queue = cardNamed("Queue");
    expect(within(queue).getByText("gone")).toBeInTheDocument();
    expect(within(queue).getByText("Missing")).toHaveAttribute("data-tone", "warn");
    expect(within(queue).queryByText("idle-9")).not.toBeInTheDocument();
    fireEvent.click(within(queue).getByRole("button", { name: "Show 4 idle consumers" }));
    expect(within(queue).getByText("idle-9")).toBeInTheDocument();
  });

  const hours = (uploads: number): AdminOverviewResponse["usage_last_24h"] =>
    ["2026-06-01T10:00:00Z", "2026-06-01T11:00:00Z"].map((bucket_start) => ({
      bucket_start,
      runs_total: 0,
      runs_succeeded: 0,
      runs_failed: 0,
      uploads,
      new_users: 0,
    }));

  it("says so in the chart's place when nothing ran", () => {
    renderConsole({ overview: { ...emptyOverview, usage_last_24h: hours(0) } });
    openOperations();

    expect(screen.getByText("No runs or uploads in the last 24 hours")).toBeInTheDocument();
    expect(screen.getByText("No run has had a tool chosen for it")).toBeInTheDocument();
    expect(screen.getByText("No running runs")).toBeInTheDocument();
    expect(document.querySelector("[data-slot='chart']")).toBeNull();
  });

  it("draws a day by the hour only when the server counted the hours", () => {
    const name = "Runs and uploads, last 24 hours";
    const { rerender } = renderConsole({ overview: { ...emptyOverview, usage_last_24h: hours(3) } });
    openOperations();
    expect(within(cardNamed(name)).queryByText(/^No runs/)).not.toBeInTheDocument();

    // One bucket holds every upload there is, whenever it came.
    const whole = { ...emptyOverview, usage_last_24h: hours(1203).slice(0, 1) };
    rerender(<AdminConsole {...baseProps()} overview={whole} />);
    expect(screen.queryByRole("heading", { name })).not.toBeInTheDocument();
    expect(screen.getByText("Runs in 24 hours")).toBeInTheDocument();
  });

  it("says what the tool counts are: runs, of all time", () => {
    renderConsole({
      overview: { ...emptyOverview, tool_usage_7d: [{ tool_name: "execute", count: 812, succeeded: 781, failed: 31 }] },
      runs: [staleRun],
      activeRunEventRunId: "run_stale",
    });
    openOperations();
    const card = cardNamed("Tools chosen for runs");
    expect(card).toHaveTextContent("All runs that had each tool, and how many of those runs failed.");
    expect(card).toHaveTextContent("812 31 failed");
    expect(card).not.toHaveTextContent(/7 days|Calls/);
    expect(fact(cardNamed("Runs"), "Tools chosen")).toBe("execute");
  });

  it("shows the server's shares as percent, and a short wait as a wait", () => {
    const pool = { ...emptyOverview.database.pool!, empty_acquire_wait_seconds: 0.4 };
    renderConsole({
      overview: {
        ...emptyOverview,
        kpis: { ...emptyOverview.kpis, runs_last_24h: 74, success_rate_last_24h: 0.932 },
        database: { ...emptyOverview.database, pool },
      },
    });
    openOperations();
    expect(screen.getByText(/succeeded · 1 running/)).toHaveTextContent("93% succeeded");
    expect(fact(cardNamed("Database"), "In use")).toBe("13%");
    expect(fact(cardNamed("Database"), "Time waited")).toBe("400 ms");
  });

  it("says that rows are from before when the next ones didn't come", () => {
    const onRefreshAll = vi.fn();
    const issue: AdminIssueRecord = {
      issue_type: "failed_run",
      severity: "high",
      message: "Sandbox stopped",
      occurred_at: "2026-06-01T00:00:00Z",
      metadata: {},
    };
    const refused = "connection refused";
    renderConsole({
      runs: [staleRun],
      runStatusFilter: "failed",
      issues: [issue],
      ...everyoneIs([makeUser()]),
      userQuery: "nobody",
      loadErrors: { runs: refused, issues: refused, users: refused },
      // The problem stays while Ultra tries again, so the page holds still.
      loadingRuns: true,
      onRefreshAll,
    });
    openOperations();
    for (const [name, title, row] of [
      ["Runs", "Ultra couldn’t load the runs", /Train a UNet model/],
      ["Recent issues", "Ultra couldn’t load the issues", /Sandbox stopped/],
    ] as const) {
      const card = cardNamed(name);
      expect(within(card).getByRole("alert")).toHaveTextContent(`${title}The list below is the last one that loaded.`);
      expect(within(card).getByRole("row", { name: row })).toBeInTheDocument();
    }
    fireEvent.click(within(cardNamed("Runs")).getByRole("button", { name: "Try again" }));
    expect(onRefreshAll).toHaveBeenCalledTimes(1);

    openUsersManagement();
    expect(within(cardNamed("Users")).getByRole("alert")).toHaveTextContent("Ultra couldn’t load the users");
    expect(screen.getByRole("row", { name: /Existing Researcher/ })).toBeInTheDocument();
  });

  it("doesn't call a run's events none when they didn't load", () => {
    const problem = { subject: "run_stale", title: "Ultra couldn’t load this run’s events", detail: "500" };
    const open = { runs: [staleRun], activeRunEventRunId: "run_stale" };
    const { rerender } = renderConsole({ ...open, actionError: problem });
    openOperations();
    expect(screen.getByText("Ultra couldn’t load this run’s events")).toBeInTheDocument();
    expect(screen.queryByText("No events recorded")).not.toBeInTheDocument();

    rerender(<AdminConsole {...baseProps()} {...open} runEventsById={{ run_stale: [] }} />);
    expect(screen.getByText("No events recorded")).toBeInTheDocument();
  });

  it("gives the focus back to the button whose action failed", () => {
    const pending = makeUser({ user_id: "user_pending", display_name: "Pending Scientist", status: "pending" });
    const accounts = everyoneIs([makeUser(), pending]);
    const props = { ...baseProps(), ...accounts, onUpdateUserStatus: vi.fn() };
    const { rerender } = render(<AdminConsole {...props} />);
    openUsersManagement();

    const reject = screen.getByRole("button", { name: "Reject user user_pending" });
    reject.focus();
    fireEvent.click(reject);
    rerender(<AdminConsole {...props} userUpdatingById={{ user_pending: true }} />);
    expect(reject).toBeDisabled();
    loseFocus();
    rerender(<AdminConsole {...props} />);
    expect(reject).toHaveFocus();
  });

  it("gives the focus back to the button that asked, after a refused answer", async () => {
    let refuse = (): void => {};
    function Console() {
      const [deleting, setDeleting] = useState({});
      return (
        <AdminConsole
          {...baseProps()}
          {...everyoneIs([makeUser()])}
          userDeletingById={deleting}
          onDeleteUser={async (id) => {
            setDeleting({ [id]: true });
            await new Promise<void>((resolve) => (refuse = resolve));
            setDeleting({});
          }}
        />
      );
    }
    render(<Console />);
    openUsersManagement();
    fireEvent.click(screen.getByRole("button", { name: /Existing Researcher/ }));
    const deactivate = screen.getByRole("button", { name: "Deactivate user user_existing" });
    deactivate.focus();
    fireEvent.click(deactivate);
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Deactivate" }));
    await waitFor(() => expect(document.body).toHaveFocus());
    expect(deactivate).toBeDisabled();
    await act(async () => refuse());
    expect(deactivate).toHaveFocus();
  });

  it("gives the focus back after a run that couldn't be cancelled or requeued", () => {
    const props = { ...baseProps(), runs: [staleRun], activeRunEventRunId: "run_stale", onRequeueRun: vi.fn() };
    const { rerender } = render(<AdminConsole {...props} />);
    openOperations();
    for (const [name, busy] of [
      ["Cancel run", { runCancellingById: { run_stale: true } }],
      ["Requeue run", { runRequeueingById: { run_stale: true } }],
    ] as const) {
      const button = screen.getByRole("button", { name });
      button.focus();
      fireEvent.click(button);
      rerender(<AdminConsole {...props} {...busy} />);
      loseFocus();
      rerender(<AdminConsole {...props} />);
      expect(button).toHaveFocus();
    }
  });

  it("goes to the row when what was done to it takes the button away", () => {
    const pending = makeUser({ user_id: "user_pending", display_name: "Pending Scientist", status: "pending" });
    const props = { ...baseProps(), ...everyoneIs([makeUser(), pending]), onUpdateUserStatus: vi.fn() };
    const { rerender } = render(<AdminConsole {...props} />);
    openUsersManagement();
    const approve = screen.getByRole("button", { name: "Approve user user_pending" });
    approve.focus();
    fireEvent.click(approve);
    const approved = everyoneIs([makeUser(), { ...pending, status: "active" }]);
    rerender(<AdminConsole {...props} {...approved} userUpdatingById={{ user_pending: true }} />);
    loseFocus();
    rerender(<AdminConsole {...props} {...approved} />);
    expect(screen.getByRole("button", { name: /Pending Scientist/ })).toHaveFocus();
  });

  it("goes to the run when it has been requeued", () => {
    const props = { ...baseProps(), runs: [staleRun], activeRunEventRunId: "run_stale", onRequeueRun: vi.fn() };
    const { rerender } = render(<AdminConsole {...props} />);
    openOperations();
    const requeue = screen.getByRole("button", { name: "Requeue run" });
    requeue.focus();
    fireEvent.click(requeue);
    expect(props.onRequeueRun).toHaveBeenCalledWith("run_stale");
    const runs = [{ ...staleRun, status: "queued", stale: false, stale_reason: null }];
    rerender(<AdminConsole {...props} runs={runs} runRequeueingById={{ run_stale: true }} />);
    loseFocus();
    rerender(<AdminConsole {...props} runs={runs} />);
    expect(screen.queryByRole("button", { name: "Requeue run" })).not.toBeInTheDocument();
    expect(document.activeElement).toHaveAttribute("aria-expanded", "true");
    expect(document.activeElement).toHaveTextContent("run_stale");
  });

  it("goes to the status when that hides the run it was done to", () => {
    const props = { ...baseProps(), runs: [staleRun], activeRunEventRunId: "run_stale" };
    const { rerender } = render(<AdminConsole {...props} />);
    openOperations();
    const cancel = screen.getByRole("button", { name: "Cancel run" });
    cancel.focus();
    fireEvent.click(cancel);
    rerender(<AdminConsole {...props} runs={[]} runCancellingById={{ run_stale: true }} />);
    loseFocus();
    rerender(<AdminConsole {...props} runs={[]} />);
    expect(screen.getByRole("combobox", { name: "Run status" })).toHaveFocus();
  });

  it("says where the list of runs ends, and that search ends there too", () => {
    const words = /most recently updated\. Search looks only in these\./;
    const runs = Array.from({ length: 250 }, (_, index) => ({ ...staleRun, run_id: `run_${index}` }));
    const { rerender } = render(<AdminConsole {...baseProps()} runs={runs} />);
    openOperations();
    expect(screen.getByText(words)).toHaveTextContent("The 250 most recently updated.");
    rerender(<AdminConsole {...baseProps()} runs={runs.slice(1)} />);
    expect(screen.queryByText(words)).not.toBeInTheDocument();
  });

  it("goes on from Refresh when Try again leaves with its problem", () => {
    const props = { ...baseProps(), overview: null, loadErrors: { overview: "a", runs: "b", issues: "c" } };
    const { rerender } = render(<AdminConsole {...props} />);
    openOperations();
    const again = screen.getByRole("button", { name: "Try again" });
    again.focus();
    fireEvent.click(again);
    // The loads start a moment after the press.
    rerender(<AdminConsole {...props} />);
    expect(again).toHaveFocus();
    rerender(<AdminConsole {...props} loadingOverview loadingRuns loadingIssues />);
    expect(again).not.toBeInTheDocument();
    rerender(<AdminConsole {...props} />);
    expect(screen.getByRole("button", { name: "Refresh" })).toHaveFocus();
  });

  it("puts a failed part's problem in that part and leaves the others alone", () => {
    const onRefreshAll = vi.fn();
    renderConsole({ loadErrors: { runs: "connection refused" }, onRefreshAll });
    openOperations();

    const runs = cardNamed("Runs");
    expect(within(runs).getByText("Ultra couldn’t load the runs")).toBeInTheDocument();
    expect(within(cardNamed("Recent issues")).getByText("No issues")).toBeInTheDocument();
    fireEvent.click(within(runs).getByRole("button", { name: "Try again" }));
    expect(onRefreshAll).toHaveBeenCalledTimes(1);
  });

  it("shows one problem, not one for each card, when nothing arrived", () => {
    const refused = "connection refused";
    renderConsole({
      overview: null,
      loadErrors: {
        overview: refused,
        issues: refused,
        runs: refused,
        users: refused,
        organizations: refused,
      },
    });

    openOperations();
    expect(screen.getByText("Ultra couldn’t load Operations")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Try again" })).toHaveLength(1);
    openUsersManagement();
    expect(screen.getByText("Ultra couldn’t load Users")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Try again" })).toHaveLength(1);
  });

  it("shows shapes on the first load and keeps what it has on the next one", () => {
    const { rerender } = renderConsole({ overview: null, loadingOverview: true, loadingRuns: true });
    openOperations();
    expect(screen.getByText("Loading operations")).toBeInTheDocument();
    expect(screen.queryByText("Stale runs")).not.toBeInTheDocument();

    rerender(<AdminConsole {...baseProps()} runs={[staleRun]} loadingOverview loadingRuns />);
    expect(screen.queryByText("Loading operations")).not.toBeInTheDocument();
    expect(screen.getByText("Stale runs")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Train a UNet model/ })).toBeInTheDocument();
  });

  it("separates user management into its own admin page", () => {
    renderConsole({
      organizations: [makeOrganization("local-org", "Local Organization")],
      users: [makeUser()],
    });
    expect(screen.queryByText("existing@example.org")).not.toBeInTheDocument();

    openUsersManagement();

    const users = cardNamed("Users");
    expect(within(users).getByText(/WorkOS signs people in/)).toBeInTheDocument();
    expect(within(users).getByText("existing@example.org")).toBeInTheDocument();
    expect(within(users).getByText("Local Organization")).toBeInTheDocument();
    expect(screen.queryByLabelText("New user email")).not.toBeInTheDocument();
    fireEvent.click(within(users).getByRole("button", { name: "Add user" }));
    expect(screen.getByLabelText("New user email")).toBeInTheDocument();
  });

  it("keeps the figures about everyone while a search narrows the table", () => {
    const everyone = everyoneIs([makeUser(), makeUser({ user_id: "user_admin", role: "admin" })]);
    const { rerender } = renderConsole(everyone);
    openUsersManagement();
    expect(figure("Users")).toBe("2");

    const searching = { ...baseProps(), ...everyone, users: [], userCount: 0, userQuery: "nobody" };
    rerender(<AdminConsole {...searching} />);
    expect(screen.getByText("No users match this search")).toBeInTheDocument();
    expect(figure("Users")).toBe("2");
    expect(figure("Admins")).toBe("1");
    expect(figure("Active")).toBe("2");

    // The page is built anew on the way back from another one.
    openOperations();
    openUsersManagement();
    expect(figure("Users")).toBe("2");
    expect(figure("Admins")).toBe("1");
  });

  it("leaves the figures out while it only knows what a search found", () => {
    renderConsole({ users: [makeUser()], userCount: 1, userQuery: "existing" });
    openUsersManagement();
    expect(screen.getByRole("row", { name: /Existing Researcher/ })).toBeInTheDocument();
    expect(screen.queryByText("Waiting for review")).not.toBeInTheDocument();
  });

  it("counts everyone, and says so when only the first of them can be told apart", () => {
    const first = [makeUser(), makeUser({ user_id: "user_admin", role: "admin" })];
    const { rerender } = renderConsole(everyoneIs(first, 1320));
    openUsersManagement();
    const stat = (label: string) =>
      screen.getByText(label, { selector: "[data-slot='stat'] dt" }).closest("[data-slot='stat']");
    expect(figure("Users")).toBe("1,320");
    expect(stat("Users")).toHaveTextContent(/^Users1,320$/);
    for (const label of ["Active", "Admins", "Waiting for review"]) {
      expect(stat(label)).toHaveTextContent("Among the first 2");
    }
    expect(cardNamed("Users")).toHaveTextContent("2 of 1,320 users, the ones with the most runs.");

    rerender(<AdminConsole {...baseProps()} {...everyoneIs(first)} />);
    expect(screen.queryByText(/Among the first/)).not.toBeInTheDocument();
    expect(cardNamed("Users")).not.toHaveTextContent("with the most runs");
  });

  it("submits admin-created user accounts", async () => {
    const onCreateUser = vi.fn().mockResolvedValue(undefined);
    renderConsole({
      organizations: [
        makeOrganization("local-org", "Local Organization"),
        makeOrganization("smithsonian", "Smithsonian"),
      ],
      users: [makeUser()],
      onCreateUser,
    });
    openUsersManagement();
    fireEvent.click(screen.getByRole("button", { name: "Add user" }));
    const dialog = screen.getByRole("dialog", { name: "Add a user" });

    fireEvent.click(within(dialog).getByRole("button", { name: "Add user" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("Enter an email address");
    expect(screen.getByLabelText("New user email")).toHaveFocus();
    fireEvent.change(screen.getByLabelText("New user email"), { target: { value: "a b@" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Add user" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("Enter a full email address, such as name@institution.edu");
    expect(screen.getByLabelText("New user email")).toHaveFocus();
    expect(onCreateUser).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("New user email"), {
      target: { value: "grace@example.org" },
    });
    fireEvent.change(screen.getByLabelText("New user display name"), {
      target: { value: "Grace Hopper" },
    });
    await chooseSelectOption("New user role", "Admin");
    await chooseSelectOption("New user org", "Smithsonian");
    fireEvent.click(within(dialog).getByRole("button", { name: "Add user" }));

    expect(onCreateUser).toHaveBeenCalledWith({
      email: "grace@example.org",
      display_name: "Grace Hopper",
      role: "admin",
      org_id: "smithsonian",
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("keeps the form and what was typed when the server refuses", async () => {
    const onCreateUser = vi.fn().mockRejectedValue(new Error("email already exists"));
    renderConsole({ users: [makeUser()], onCreateUser });
    openUsersManagement();
    fireEvent.click(screen.getByRole("button", { name: "Add user" }));
    const dialog = screen.getByRole("dialog", { name: "Add a user" });
    fireEvent.change(screen.getByLabelText("New user email"), {
      target: { value: "grace@example.org" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Add user" }));

    expect(await within(dialog).findByText("Ultra couldn’t add this user")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Details" }));
    expect(within(dialog).getByText("email already exists")).toBeInTheDocument();
    expect(screen.getByLabelText("New user email")).toHaveValue("grace@example.org");
  });

  it("can't be closed while it saves, so the refusal is seen", async () => {
    let refuse: (cause: Error) => void = () => {};
    const onCreateUser = vi.fn(() => new Promise<void>((_resolve, reject) => (refuse = reject)));
    renderConsole({ onCreateUser });
    openUsersManagement();
    fireEvent.click(screen.getByRole("button", { name: "Add user" }));
    const dialog = screen.getByRole("dialog", { name: "Add a user" });
    fireEvent.change(screen.getByLabelText("New user email"), { target: { value: "grace@example.org" } });
    const submit = within(dialog).getByRole("button", { name: "Add user" });
    submit.focus();
    fireEvent.click(submit);
    await waitFor(() => expect(submit).toBeDisabled());

    fireEvent.keyDown(dialog, { key: "Escape" });
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(within(dialog).queryByRole("button", { name: "Close" })).not.toBeInTheDocument();
    expect(dialog).toBeInTheDocument();
    loseFocusIn(dialog);

    await act(async () => refuse(new Error("email already exists")));
    expect(within(dialog).getByRole("alert")).toHaveTextContent("Ultra couldn’t add this user");
    expect(submit).toHaveFocus();
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("tells organizations with one name apart by their ids", async () => {
    renderConsole({
      organizations: [makeOrganization("lab-east", "Vision Lab"), makeOrganization("lab-west", "Vision Lab")],
      users: [makeUser()],
    });
    openUsersManagement();
    fireEvent.click(screen.getByRole("button", { name: "Add user" }));
    await chooseSelectOption("New user org", "Vision Lab, lab-west");
    expect(screen.getByRole("combobox", { name: "New user org" })).toHaveTextContent("lab-west");
  });

  it("asks before it deactivates an account", async () => {
    const onDeleteUser = vi.fn();
    renderConsole({ users: [makeUser()], onDeleteUser });
    openUsersManagement();
    expect(screen.queryByRole("button", { name: /Deactivate user/ })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Existing Researcher/ }));
    const opener = screen.getByRole("button", { name: "Deactivate user user_existing" });
    fireEvent.click(opener);
    const question = screen.getByRole("alertdialog", { name: "Deactivate Existing Researcher?" });
    expect(question).toHaveTextContent("until you re-enable the account");
    fireEvent.click(within(question).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(opener).toHaveFocus());
    expect(onDeleteUser).not.toHaveBeenCalled();

    fireEvent.click(opener);
    fireEvent.click(
      within(screen.getByRole("alertdialog")).getByRole("button", { name: "Deactivate" })
    );
    expect(onDeleteUser).toHaveBeenCalledWith("user_existing");
  });

  it("re-enables a deactivated account without a question", () => {
    const onUpdateUserStatus = vi.fn();
    renderConsole({ users: [makeUser({ status: "disabled" })], onUpdateUserStatus });
    openUsersManagement();
    expect(screen.getByText("Deactivated")).toHaveAttribute("data-tone", "quiet");
    fireEvent.click(screen.getByRole("button", { name: /Existing Researcher/ }));
    fireEvent.click(screen.getByRole("button", { name: "Re-enable user user_existing" }));
    expect(onUpdateUserStatus).toHaveBeenCalledWith("user_existing", "active");
  });

  it("puts whoever is waiting first, with both answers in the row", () => {
    const onUpdateUserStatus = vi.fn();
    renderConsole({
      ...everyoneIs([
        makeUser(),
        makeUser({
          user_id: "workos:user_pending",
          email: "pending@example.org",
          display_name: "Pending Scientist",
          status: "pending",
        }),
      ]),
      onUpdateUserStatus,
    });
    openUsersManagement();

    expect(screen.getByText("Waiting for review")).toBeInTheDocument();
    const [, first] = within(cardNamed("Users")).getAllByRole("row");
    expect(within(first).getByText("Pending Scientist")).toBeInTheDocument();
    expect(within(first).getByText("Waiting")).toHaveAttribute("data-tone", "warn");
    fireEvent.click(screen.getByRole("button", { name: "Approve user workos:user_pending" }));
    fireEvent.click(screen.getByRole("button", { name: "Reject user workos:user_pending" }));

    expect(onUpdateUserStatus.mock.calls).toEqual([
      ["workos:user_pending", "active"],
      ["workos:user_pending", "rejected"],
    ]);
    // Answering is not opening.
    expect(within(first).getByRole("button", { name: /Pending Scientist/ })).toHaveAttribute(
      "aria-expanded",
      "false"
    );
  });

  it("says what couldn't be done beside the account it was about", () => {
    renderConsole({
      users: [makeUser(), makeUser({ user_id: "user_other", display_name: "Someone Else" })],
      actionError: {
        subject: "user_other",
        title: "Ultra couldn’t deactivate this account",
        detail: "conflict",
      },
    });
    openUsersManagement();
    const row = screen.getByText("Ultra couldn’t deactivate this account").closest("tr");
    expect(within(row as HTMLElement).getByText("Someone Else")).toBeInTheDocument();
  });

  it("says that an organization is disabled where there is no column for it", () => {
    renderConsole({
      organizations: [
        makeOrganization("vision-lab", "Vision Lab"),
        { ...makeOrganization("old-lab", "Old Lab"), status: "disabled" },
      ],
    });
    openUsersManagement();
    const under = (name: RegExp) =>
      screen.getByRole("row", { name }).querySelector("td:first-child [data-slot='status']");
    expect(under(/Old Lab/)).toHaveTextContent("Disabled");
    expect(under(/Old Lab/)).toHaveClass("@2xl:hidden");
    expect(under(/Vision Lab/)).toBeNull();
  });

  it("submits admin-created organizations", async () => {
    const onCreateOrganization = vi.fn().mockResolvedValue(undefined);
    renderConsole({
      organizations: [makeOrganization("local-org", "Local Organization")],
      onCreateOrganization,
    });
    openUsersManagement();
    fireEvent.click(screen.getByRole("button", { name: "Add organization" }));
    const dialog = screen.getByRole("dialog", { name: "Add an organization" });

    fireEvent.change(screen.getByLabelText("New org id"), {
      target: { value: "allen-institute" },
    });
    fireEvent.change(screen.getByLabelText("New org name"), {
      target: { value: "Allen Institute" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Add organization" }));

    expect(onCreateOrganization).toHaveBeenCalledWith({
      org_id: "allen-institute",
      name: "Allen Institute",
      status: "active",
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });
});
