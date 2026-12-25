import { Fragment, useId, useMemo, useRef, useState } from "react";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";

import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { SearchField } from "@/components/ui/field";
import { Loading } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Stat, Stats } from "@/components/ui/stats";
import { Status, type StatusTone } from "@/components/ui/status";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatBytes } from "@/lib/format";
import { plural, sentenceCase } from "@/lib/words";
import type {
  AdminActivityPeriod,
  AdminDatabaseQueryStats,
  AdminIssueRecord,
  AdminOverviewResponse,
  AdminQueueConsumerDiagnostic,
  AdminQueueDiagnostics,
  AdminRunRecord,
  AdminUsageBucket,
  RunEvent,
} from "../types";
import {
  AdminBars,
  AdminCard,
  AdminFacts,
  AdminLoadProblem,
  ConfirmButton,
  EndDot,
  NoData,
  OpenRow,
  OpenRowName,
  OpenTable,
  TableSkeleton,
  useRowActionFocus,
  type AdminActionError,
  type AdminLoadErrors,
} from "./AdminParts";
import {
  countSteps,
  formatAdminDateTime,
  formatCount,
  formatDuration,
  formatShare,
} from "./admin-format";

export type AdminOperationsProps = {
  overview: AdminOverviewResponse | null;
  runs: AdminRunRecord[];
  issues: AdminIssueRecord[];
  loadingOverview: boolean;
  loadingRuns: boolean;
  loadingIssues: boolean;
  loadErrors: AdminLoadErrors;
  actionError: AdminActionError | null;
  runCancellingById: Record<string, boolean>;
  runRequeueingById: Record<string, boolean>;
  deletingConversationKey: string | null;
  activeRunEventRunId: string | null;
  runEventsById: Record<string, RunEvent[]>;
  runEventsLoadingById: Record<string, boolean>;
  runStatusFilter: string;
  runQuery: string;
  onRunStatusFilterChange: (value: string) => void;
  onRunQueryChange: (value: string) => void;
  onRefresh: () => void;
  onCancelRun: (runId: string) => void;
  onRequeueRun?: (runId: string) => void;
  onDeleteConversation: (conversationId: string, userId: string) => void;
  onInspectRunEvents: (runId: string) => void;
};

/** Select has no empty value, so "every status" gets a name of its own here. */
const ANY_STATUS = "any";
const RUN_STATUSES = [
  { value: ANY_STATUS, label: "All statuses" },
  { value: "running", label: "Running" },
  { value: "queued", label: "Queued" },
  { value: "failed", label: "Failed" },
  { value: "succeeded", label: "Succeeded" },
  { value: "canceled", label: "Canceled" },
];

const usageChartConfig = {
  runs_total: { label: "Runs", color: "var(--chart-1)" },
  runs_failed: { label: "Failed runs", color: "var(--chart-2)" },
  uploads: { label: "Uploads", color: "var(--chart-3)" },
};
const USAGE_SERIES = ["runs_total", "runs_failed", "uploads"] as const;

const ACTIVITY_PERIODS = [
  { label: "Daily", head: "24 h" },
  { label: "Weekly", head: "7 days" },
  { label: "Monthly", head: "30 days" },
  { label: "Total", head: "All time" },
];
const ACTIVITY_METRICS: Array<{ label: string; value: (period: AdminActivityPeriod) => number }> = [
  { label: "Messages", value: (period) => period.messages },
  { label: "Tool calls", value: (period) => period.tool_calls },
  { label: "Active users", value: (period) => period.active_users },
  { label: "Runs", value: (period) => period.runs },
  { label: "Failed runs", value: (period) => period.failed_runs },
  { label: "Artifacts", value: (period) => period.artifacts },
];

const ISSUE_NAMES: Record<string, string> = {
  failed_run: "Failed run",
  failed_upload_session: "Failed upload",
  stalled_run: "Stalled run",
};

/** Healthy consumers that are waiting for work fold away after this many. */
const CONSUMERS_SHOWN = 6;
/** How many runs Admin asks the server for. The server searches in no more than these either. */
const RUNS_ASKED_FOR = 250;
/** The events worth reading in place are the latest ones. */
const EVENTS_SHOWN = 12;

/** The part of an id that tells it from the others: `run_7f3a91c0d2` is "7f3a91c0". */
const shortId = (id: string): string => id.replace(/^[a-z]+_/, "").slice(0, 8);

const formatHour = (iso: string): string => {
  const parsed = new Date(iso);
  return Number.isNaN(parsed.valueOf()) ? iso : parsed.toLocaleTimeString([], { hour: "numeric" });
};

const formatMilliseconds = (value: number | null | undefined): string => {
  const numeric = Number(value ?? 0);
  if (!Number.isFinite(numeric) || numeric <= 0) {
    return "0 ms";
  }
  return numeric >= 1000 ? `${(numeric / 1000).toFixed(2)} s` : `${numeric.toFixed(numeric >= 10 ? 0 : 1)} ms`;
};

const isRecoverableRunStatus = (status: string): boolean =>
  ["queued", "pending", "running", "waiting_for_input", "waiting_for_task"].includes(status.toLowerCase());

/* Running is the one that moves. Failed needs someone; stale is worth a look. Queued, succeeded and
   canceled are simply what happened, so they are words and nothing else. */
const runStatus = (run: AdminRunRecord): { tone: StatusTone; words: string } => {
  const status = run.status.toLowerCase();
  const words = sentenceCase(run.status);
  if (run.stale) {
    return { tone: "warn", words: `${words}, stale` };
  }
  return { tone: status === "running" ? "live" : status === "failed" ? "bad" : "quiet", words };
};

const issueTone = (severity: string): StatusTone =>
  severity === "high" ? "bad" : severity === "medium" ? "warn" : "quiet";

const describeLastEvent = (run: AdminRunRecord): string => {
  if (run.last_event_kind) {
    return run.last_event_sequence ? `${run.last_event_kind} #${run.last_event_sequence}` : run.last_event_kind;
  }
  return run.event_count > 0 ? plural(run.event_count, "event") : "No worker events";
};

const describeLease = (run: AdminRunRecord): string | null => {
  const workerId = String(run.lease_worker_id ?? "").trim();
  if (!workerId) {
    return null;
  }
  if (run.lease_expired) {
    return `Expired · ${workerId}`;
  }
  return run.lease_active && run.lease_seconds_remaining != null
    ? `${formatDuration(run.lease_seconds_remaining)} left · ${workerId}`
    : workerId;
};

const eventPayload = (event: RunEvent): Record<string, unknown> =>
  event.payload && typeof event.payload === "object" ? event.payload : {};

const eventName = (event: RunEvent): string => {
  const payload = eventPayload(event);
  const kind = String(payload.event_kind ?? event.event_type ?? "run_event");
  const sequence = Number(payload.sequence);
  return Number.isFinite(sequence) && sequence > 0 ? `${kind} #${Math.floor(sequence)}` : kind;
};

const eventDetail = (event: RunEvent): string | null => {
  const payload = eventPayload(event);
  for (const key of ["message", "delta", "stage", "tool_name", "artifact_id"]) {
    const value = String(payload[key] ?? "").trim();
    if (value) {
      return value;
    }
  }
  return null;
};

/** By the hour. A server that sends the whole day as one amount has nothing to draw: the figures below say it. */
function UsageCard({ buckets }: { buckets: AdminUsageBucket[] }) {
  const series = useMemo(
    () => buckets.map((bucket) => ({ ...bucket, hour: formatHour(bucket.bucket_start) })),
    [buckets]
  );
  const busy = series.some((row) => USAGE_SERIES.some((key) => row[key] > 0));
  if (series.length < 2) {
    return null;
  }
  return (
    <AdminCard title="Runs and uploads, last 24 hours" note="Counted by the hour they started.">
      {busy ? (
        <ChartContainer config={usageChartConfig} className="aspect-auto h-55 w-full">
          <LineChart aria-label="Runs and uploads, last 24 hours" data={series} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="hour" tickLine={false} tickMargin={8} minTickGap={16} interval="equidistantPreserveStart" />
            <YAxis
              width="auto"
              tickLine={false}
              axisLine={false}
              allowDecimals={false}
              tickCount={countSteps(series.flatMap((row) => USAGE_SERIES.map((key) => row[key])))}
            />
            <ChartTooltip content={<ChartTooltipContent indicator="line" />} />
            <ChartLegend itemSorter={null} content={<ChartLegendContent />} />
            {USAGE_SERIES.map((key) => (
              <Line
                key={key}
                type="monotone"
                dataKey={key}
                stroke={`var(--color-${key})`}
                strokeWidth={2}
                dot={<EndDot last={series.length - 1} />}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ChartContainer>
      ) : (
        <NoData className="h-30">No runs or uploads in the last 24 hours</NoData>
      )}
    </AdminCard>
  );
}

function OverviewStats({ kpis }: { kpis: AdminOverviewResponse["kpis"] }) {
  const activeShare = kpis.total_users > 0 ? kpis.active_users_24h / kpis.total_users : 0;
  return (
    <Stats className="grid-cols-2 @md:grid-cols-3 @4xl:grid-cols-6">
      <Stat label="Users" value={formatCount(kpis.total_users)}>
        {`${formatCount(kpis.active_users_24h)} active in 24 hours · ${formatShare(activeShare)}`}
      </Stat>
      <Stat label="Conversations" value={formatCount(kpis.total_conversations)}>
        {`${formatCount(kpis.conversations_started_24h)} started in 24 hours · ${formatCount(Math.round(kpis.avg_messages_per_conversation * 10) / 10)} messages each`}
      </Stat>
      <Stat label="Messages" value={formatCount(kpis.total_messages)}>
        {`${formatCount(kpis.user_messages_last_24h)} asked and ${formatCount(kpis.assistant_messages_last_24h)} answered in 24 hours`}
      </Stat>
      <Stat label="Runs in 24 hours" value={formatCount(kpis.runs_last_24h)}>
        {kpis.runs_last_24h > 0 ? `${formatShare(kpis.success_rate_last_24h)} succeeded · ` : null}
        {`${formatCount(kpis.running_runs)} running, ${formatCount(kpis.failed_runs_24h)} failed`}
      </Stat>
      <Stat label="Stale runs" value={formatCount(kpis.stale_running_runs)}>
        Running, but silent for 5 minutes or more
      </Stat>
      <Stat label="Uploads" value={formatCount(kpis.total_uploads)}>
        {`${formatBytes(kpis.total_storage_bytes)} stored · ${formatCount(kpis.soft_deleted_uploads)} deleted`}
      </Stat>
    </Stats>
  );
}

function IssuesCard({
  issues,
  loading,
  loadError,
  onRetry,
}: {
  issues: AdminIssueRecord[];
  loading: boolean;
  loadError?: string | null;
  onRetry: () => void;
}) {
  return (
    <AdminCard title="Recent issues" note="Runs and uploads that failed or stopped moving.">
      {issues.length > 0 && loadError ? (
        <AdminLoadProblem stale title="Ultra couldn’t load the issues" details={loadError} onRetry={onRetry} />
      ) : null}
      {issues.length > 0 ? (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Severity</TableHead>
              <TableHead>What happened</TableHead>
              <TableHead className="@max-2xl:hidden">User</TableHead>
              <TableHead className="@max-2xl:hidden">When</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {issues.map((issue, index) => {
              const user = issue.user_id || "Unknown";
              const when = formatAdminDateTime(issue.occurred_at);
              return (
                <TableRow key={`${issue.issue_type}-${issue.run_id || issue.upload_id || index}`}>
                  <TableCell className="py-3 align-top">
                    <Status tone={issueTone(issue.severity.toLowerCase())}>{sentenceCase(issue.severity)}</Status>
                  </TableCell>
                  <TableCell className="py-3">
                    <p className="text-action">{ISSUE_NAMES[issue.issue_type] ?? sentenceCase(issue.issue_type)}</p>
                    <p className="text-small whitespace-pre-wrap text-ink-secondary [overflow-wrap:anywhere]">
                      {issue.message}
                    </p>
                    <p className="mt-1 text-caption text-muted-foreground [overflow-wrap:anywhere]">
                      {issue.run_id ? `Run ${shortId(issue.run_id)}` : null}
                      {issue.run_id && issue.upload_id ? " · " : null}
                      {issue.upload_id ? `Upload ${shortId(issue.upload_id)}` : null}
                      <span className="@2xl:hidden">
                        {issue.run_id || issue.upload_id ? " · " : null}
                        {user} · {when}
                      </span>
                    </p>
                  </TableCell>
                  <TableCell className="py-3 align-top text-ink-secondary [overflow-wrap:anywhere] @max-2xl:hidden">
                    {user}
                  </TableCell>
                  <TableCell className="py-3 align-top whitespace-nowrap text-ink-secondary @max-2xl:hidden">
                    {when}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      ) : loading ? (
        <TableSkeleton rows={2} />
      ) : loadError ? (
        <AdminLoadProblem title="Ultra couldn’t load the issues" details={loadError} onRetry={onRetry} />
      ) : (
        <p className="text-body text-muted-foreground">No issues</p>
      )}
    </AdminCard>
  );
}

function RunDetail({
  run,
  events,
  eventsLoading,
  actionError,
  cancelling,
  requeueing,
  deletingConversationKey,
  onCancelRun,
  onRequeueRun,
  onDeleteConversation,
}: {
  run: AdminRunRecord;
  /** Undefined until they have been loaded once. */
  events: RunEvent[] | undefined;
  eventsLoading: boolean;
  actionError: AdminActionError | null;
  cancelling: boolean;
  requeueing: boolean;
} & Pick<
  AdminOperationsProps,
  "deletingConversationKey" | "onCancelRun" | "onRequeueRun" | "onDeleteConversation"
>) {
  const recoverable = isRecoverableRunStatus(run.status);
  const conversationKey = `${run.user_id || ""}:${run.conversation_id || ""}`;
  const deleting = deletingConversationKey === conversationKey;
  const lease = describeLease(run);
  const problem =
    actionError && (actionError.subject === run.run_id || actionError.subject === conversationKey)
      ? actionError
      : null;
  return (
    <div className="grid gap-4 pt-1 pb-4 @2xl:pl-6">
      <AdminFacts
        facts={[
          { label: "User", value: run.user_id || "—" },
          { label: "Updated", value: formatAdminDateTime(run.updated_at), className: "@2xl:hidden" },
          { label: "Duration", value: formatDuration(run.duration_seconds), className: "@2xl:hidden" },
          { label: "Last event", value: describeLastEvent(run), code: Boolean(run.last_event_kind) },
          ...(run.last_activity_age_seconds != null
            ? [{ label: "Silent for", value: formatDuration(run.last_activity_age_seconds) }]
            : []),
          {
            label: "Events so far",
            value: [
              plural(run.message_delta_count, "delta"),
              plural(run.tool_call_count, "tool"),
              plural(run.artifact_count, "artifact"),
              plural(run.heartbeat_count, "heartbeat"),
            ].join(" · "),
            className: "col-span-2",
          },
          ...(lease ? [{ label: "Lease", value: lease, className: "col-span-2" }] : []),
          ...(run.last_tool_name ? [{ label: "Last tool", value: run.last_tool_name, code: true }] : []),
          ...(run.tool_names.length > 0
            ? [{ label: "Tools chosen", value: run.tool_names.join(", "), code: true }]
            : []),
        ]}
      />

      <section className="grid gap-2">
        <h3 className="text-action">
          {events && events.length > EVENTS_SHOWN ? `Last ${EVENTS_SHOWN} of ${events.length} events` : "Events"}
        </h3>
        {events && events.length > 0 ? (
          <ol className="grid gap-1">
            {events.slice(-EVENTS_SHOWN).map((event, index) => (
              <li
                key={`${eventName(event)}-${index}`}
                className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 text-small text-ink-secondary @2xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)_auto]"
              >
                <span className="font-mono text-code text-foreground [overflow-wrap:anywhere]">
                  {eventName(event)}
                </span>
                <span className="[overflow-wrap:anywhere] @max-2xl:order-last @max-2xl:col-span-full">
                  {eventDetail(event)}
                </span>
                <time dateTime={event.ts} className="text-right text-caption leading-5 text-muted-foreground tabular-nums">
                  {formatAdminDateTime(event.ts)}
                </time>
              </li>
            ))}
          </ol>
        ) : eventsLoading ? (
          <Loading label="Loading this run’s events" />
        ) : (
          <p className="text-body text-muted-foreground">{events ? "No events recorded" : "Not loaded"}</p>
        )}
      </section>

      {problem ? <Problem title={problem.title} details={problem.detail} /> : null}

      <div className="flex flex-wrap gap-2">
        {run.stale && recoverable && onRequeueRun ? (
          <Button
            type="button"
            variant="outline"
            disabled={requeueing}
            onClick={() => onRequeueRun(run.run_id)}
          >
            {requeueing ? "Requeueing…" : "Requeue run"}
          </Button>
        ) : null}
        {recoverable ? (
          <Button
            type="button"
            variant="outline"
            disabled={cancelling}
            onClick={() => onCancelRun(run.run_id)}
          >
            {cancelling ? "Canceling…" : "Cancel run"}
          </Button>
        ) : null}
        {run.user_id && run.conversation_id ? (
          <ConfirmButton
            variant="outline"
            disabled={deleting}
            question="Delete this chat?"
            consequence={`Its messages, results and files leave ${run.user_id}’s account. You can’t undo this.`}
            confirmLabel="Delete chat"
            onConfirm={() => onDeleteConversation(run.conversation_id ?? "", run.user_id ?? "")}
          >
            {deleting ? "Deleting…" : "Delete chat"}
          </ConfirmButton>
        ) : null}
      </div>
    </div>
  );
}

function RunsCard(props: AdminOperationsProps) {
  const {
    runs,
    loadingRuns,
    loadErrors,
    activeRunEventRunId,
    runStatusFilter,
    runQuery,
    onRunStatusFilterChange,
    onRunQueryChange,
    onInspectRunEvents,
  } = props;
  const detailId = useId();
  // A run that was cancelled isn't running any more, and the status it is filtered by hides it.
  const statusRef = useRef<HTMLButtonElement>(null);
  const startedOn = useRowActionFocus(
    [props.runCancellingById, props.runRequeueingById],
    () => statusRef.current
  );
  const statusWord = RUN_STATUSES.find((option) => option.value === runStatusFilter)?.label.toLowerCase();
  return (
    <AdminCard title="Runs" note="Open a run to see what it is doing, cancel it, or requeue it when it is stale.">
      <div className="mb-2 flex gap-2">
        <SearchField
          value={runQuery}
          onChange={(event) => onRunQueryChange(event.target.value)}
          onClear={() => onRunQueryChange("")}
          placeholder="Search runs"
          aria-label="Search runs by id, goal, user or conversation"
          className="flex-1"
        />
        <Select
          value={runStatusFilter || ANY_STATUS}
          onValueChange={(value) => onRunStatusFilterChange(value === ANY_STATUS ? "" : value)}
        >
          <SelectTrigger ref={statusRef} aria-label="Run status" className="min-w-32">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {RUN_STATUSES.map((option) => (
              <SelectItem key={option.value} value={option.value}>
                {option.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      {runs.length > 0 && loadErrors.runs ? (
        <AdminLoadProblem
          stale
          title="Ultra couldn’t load the runs"
          details={loadErrors.runs}
          onRetry={props.onRefresh}
        />
      ) : null}
      {runs.length > 0 ? (
        <OpenTable aria-busy={loadingRuns || undefined}>
          <TableHeader>
            <TableRow>
              <TableHead>Run</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="@max-2xl:hidden">User</TableHead>
              <TableHead className="@max-2xl:hidden">Updated</TableHead>
              <TableHead numeric className="@max-2xl:hidden">
                Duration
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {runs.map((run) => {
              const open = activeRunEventRunId === run.run_id;
              const status = runStatus(run);
              return (
                <Fragment key={run.run_id}>
                  <OpenRow data-row={run.run_id} open={open} onToggle={() => onInspectRunEvents(run.run_id)}>
                    <TableCell className="w-full">
                      <OpenRowName open={open} controls={detailId} name={run.goal || "No goal recorded"}>
                        <span className="font-mono text-code text-muted-foreground group-hover/open:text-ink-secondary [overflow-wrap:anywhere]">
                          {run.run_id}
                        </span>
                        {run.stale && run.stale_reason ? (
                          <span className="text-small text-ink-secondary [overflow-wrap:anywhere]">
                            {run.stale_reason}
                          </span>
                        ) : null}
                      </OpenRowName>
                    </TableCell>
                    <TableCell>
                      <Status tone={status.tone}>{status.words}</Status>
                    </TableCell>
                    <TableCell className="max-w-40 truncate text-ink-secondary @max-2xl:hidden">
                      {run.user_id || "—"}
                    </TableCell>
                    <TableCell className="whitespace-nowrap text-ink-secondary @max-2xl:hidden">
                      {formatAdminDateTime(run.updated_at)}
                    </TableCell>
                    <TableCell numeric className="whitespace-nowrap @max-2xl:hidden">
                      {formatDuration(run.duration_seconds)}
                    </TableCell>
                  </OpenRow>
                  {open ? (
                    <TableRow id={detailId}>
                      <TableCell colSpan={5} className="align-top">
                        <RunDetail
                          run={run}
                          events={props.runEventsById[run.run_id]}
                          eventsLoading={Boolean(props.runEventsLoadingById[run.run_id])}
                          actionError={props.actionError}
                          cancelling={Boolean(props.runCancellingById[run.run_id])}
                          requeueing={Boolean(props.runRequeueingById[run.run_id])}
                          deletingConversationKey={props.deletingConversationKey}
                          onCancelRun={(runId) => {
                            startedOn(runId);
                            props.onCancelRun(runId);
                          }}
                          onRequeueRun={
                            props.onRequeueRun &&
                            ((runId) => {
                              startedOn(runId);
                              props.onRequeueRun?.(runId);
                            })
                          }
                          onDeleteConversation={props.onDeleteConversation}
                        />
                      </TableCell>
                    </TableRow>
                  ) : null}
                </Fragment>
              );
            })}
          </TableBody>
        </OpenTable>
      ) : loadingRuns ? (
        // The first load is one wait, and the top of the page already says so.
        props.overview ? (
          <Loading label="Loading runs">
            <TableSkeleton />
          </Loading>
        ) : (
          <TableSkeleton />
        )
      ) : loadErrors.runs ? (
        <AdminLoadProblem
          className="pt-2"
          title="Ultra couldn’t load the runs"
          details={loadErrors.runs}
          onRetry={props.onRefresh}
        />
      ) : (
        <NoData className="h-24">
          {runQuery.trim()
            ? "No runs match this search"
            : runStatusFilter
              ? `No ${statusWord} runs`
              : "No runs yet"}
        </NoData>
      )}
      {runs.length >= RUNS_ASKED_FOR && !runQuery.trim() ? (
        <p className="mt-3 pl-3 text-small text-muted-foreground">
          {`The ${formatCount(runs.length)} most recently updated. Search looks only in these.`}
        </p>
      ) : null}
    </AdminCard>
  );
}

function ActivityCard({ activity }: { activity: AdminActivityPeriod[] }) {
  const periods = ACTIVITY_PERIODS.map((column) => ({
    ...column,
    period: activity.find((period) => period.label === column.label),
  }));
  return (
    <AdminCard title="Activity" note="Tool calls are counted when they start.">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Counted</TableHead>
            {periods.map((column) => (
              <TableHead key={column.label} numeric className="px-2">
                {column.head}
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {ACTIVITY_METRICS.map((metric) => (
            <TableRow key={metric.label}>
              <th scope="row" className="h-(--control-lg) pr-2 text-left font-normal whitespace-nowrap">
                {metric.label}
              </th>
              {periods.map((column) => (
                <TableCell key={column.label} numeric className="px-2">
                  {column.period ? formatCount(metric.value(column.period)) : "—"}
                </TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </AdminCard>
  );
}

function ToolsCard({ tools }: { tools: AdminOverviewResponse["tool_usage_7d"] }) {
  const most = Math.max(0, ...tools.map((tool) => tool.count));
  return (
    <AdminCard title="Tools chosen for runs" note="All runs that had each tool, and how many of those runs failed.">
      {most > 0 ? (
        <AdminBars
          bars={tools.map((tool) => ({
            label: tool.tool_name,
            value: formatCount(tool.count),
            detail: tool.failed > 0 ? `${formatCount(tool.failed)} failed` : null,
            share: (tool.count / most) * 100,
            code: true,
          }))}
        />
      ) : (
        <NoData className="h-24">No run has had a tool chosen for it</NoData>
      )}
    </AdminCard>
  );
}

function RuntimeCard({ runtime }: { runtime: AdminOverviewResponse["runtime"] }) {
  return (
    <AdminCard
      title="Runtime"
      note="Where Ultra keeps its data and how it hands out work."
      aside={
        <Status tone={runtime.nats_configured ? "quiet" : "warn"}>
          {runtime.nats_configured ? "NATS JetStream" : "Local stub"}
        </Status>
      }
    >
      <AdminFacts
        facts={[
          { label: "Dispatch", value: runtime.dispatch_mode, code: true },
          { label: "Workers", value: runtime.stub_worker_enabled ? "Stub worker" : "External workers" },
          { label: "Store", value: sentenceCase(runtime.store_backend) },
          { label: "Jobs", value: runtime.nats_jobs_subject ?? runtime.job_transport, code: true },
          { label: "Events", value: runtime.nats_events_subject ?? runtime.event_transport, code: true },
          {
            label: "Cancel",
            value: runtime.nats_cancel_subject ?? "Not set up",
            code: Boolean(runtime.nats_cancel_subject),
          },
          {
            label: "Recovery",
            value: runtime.run_recovery_enabled
              ? `Every ${formatDuration(runtime.run_recovery_interval_seconds)}`
              : "Off",
          },
        ]}
      />
    </AdminCard>
  );
}

function DatabaseCard({ database }: { database: AdminOverviewResponse["database"] }) {
  const pool = database.pool;
  return (
    <AdminCard
      title="Database"
      note="How busy the Postgres connections are."
      aside={
        <Status tone={database.available && !database.error ? "quiet" : "warn"}>
          {database.available ? "Postgres" : "Unavailable"}
        </Status>
      }
    >
      <div className="grid gap-4">
        {pool ? (
          <AdminFacts
            facts={[
              { label: "In use", value: formatShare(pool.saturation) },
              { label: "Had to wait", value: formatShare(pool.wait_ratio) },
              { label: "Connections", value: `${formatCount(pool.acquired_conns)} of ${formatCount(pool.max_conns)}` },
              { label: "Idle", value: formatCount(pool.idle_conns) },
              { label: "Time waited", value: formatDuration(pool.empty_acquire_wait_seconds) },
              { label: "Gave up waiting", value: formatCount(pool.canceled_acquire_count) },
            ]}
          />
        ) : null}
        {database.error ? (
          <Problem title="Ultra couldn’t read all of the database’s figures" details={database.error} />
        ) : pool ? null : (
          <p className="text-body text-muted-foreground">No connections to show</p>
        )}
      </div>
    </AdminCard>
  );
}

function SlowQueriesCard({ queries }: { queries: AdminDatabaseQueryStats[] }) {
  return (
    <AdminCard title="Slowest queries" note="Average time of each, since the database last reset its counts.">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Query</TableHead>
            <TableHead numeric>Average</TableHead>
            <TableHead numeric className="@max-2xl:hidden">
              Calls
            </TableHead>
            <TableHead numeric className="@max-2xl:hidden">
              Rows
            </TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {queries.map((query) => (
            <TableRow key={`${query.query_id}-${query.calls}`}>
              <TableCell className="py-3">
                <code className="block font-mono text-code text-ink-secondary [overflow-wrap:anywhere]">
                  {query.query}
                </code>
                <span className="mt-1 block text-caption text-muted-foreground @2xl:hidden">
                  {`${plural(query.calls, "call")} · ${plural(query.rows, "row")}`}
                </span>
              </TableCell>
              <TableCell numeric className="py-3 align-top whitespace-nowrap">
                {formatMilliseconds(query.mean_exec_ms)}
              </TableCell>
              <TableCell numeric className="py-3 align-top @max-2xl:hidden">
                {formatCount(query.calls)}
              </TableCell>
              <TableCell numeric className="py-3 align-top @max-2xl:hidden">
                {formatCount(query.rows)}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </AdminCard>
  );
}

const consumerNeedsALook = (consumer: AdminQueueConsumerDiagnostic): boolean =>
  !consumer.active ||
  Boolean(consumer.error) ||
  consumer.pending_messages > 0 ||
  consumer.in_flight_messages > 0 ||
  consumer.redelivered_messages > 0;

/** The three numbers in words, for a phone, where they have no columns. */
const describeBacklog = (consumer: AdminQueueConsumerDiagnostic): string => {
  const parts = [
    [consumer.pending_messages, "pending"],
    [consumer.in_flight_messages, "in flight"],
    [consumer.redelivered_messages, "redelivered"],
  ] as const;
  const words = parts.filter(([count]) => count > 0).map(([count, word]) => `${formatCount(count)} ${word}`);
  return words.length > 0 ? ` · ${words.join(", ")}` : "";
};

function QueueCard({ queue }: { queue: AdminQueueDiagnostics }) {
  const [showAll, setShowAll] = useState(false);
  const consumers = queue.consumers ?? [];
  const shown = showAll
    ? consumers
    : consumers.filter((consumer, index) => index < CONSUMERS_SHOWN || consumerNeedsALook(consumer));
  return (
    <AdminCard
      title="Queue"
      note="The stream of jobs and events, and who reads from it."
      aside={
        <Status tone={queue.available ? "quiet" : queue.error ? "bad" : "warn"}>
          {queue.available ? "Connected" : "Unavailable"}
        </Status>
      }
    >
      <div className="grid gap-4">
        {queue.available ? (
          <AdminFacts
            facts={[
              { label: "Stream", value: queue.stream ?? "Not set up", code: Boolean(queue.stream) },
              { label: "Messages", value: formatCount(queue.stream_messages) },
              { label: "Consumers", value: formatCount(queue.consumer_count) },
              { label: "Last sequence", value: formatCount(queue.last_sequence) },
            ]}
          />
        ) : null}
        {queue.error ? (
          <Problem title="Ultra couldn’t read the queue" details={queue.error} />
        ) : queue.available ? null : (
          <p className="text-body text-muted-foreground">This deployment has no queue</p>
        )}
      </div>
      {shown.length > 0 ? (
        <Table containerClassName="mt-4">
          <TableHeader>
            <TableRow>
              <TableHead>Consumer</TableHead>
              <TableHead numeric className="@max-2xl:hidden">
                Pending
              </TableHead>
              <TableHead numeric className="@max-2xl:hidden">
                In flight
              </TableHead>
              <TableHead numeric className="@max-2xl:hidden">
                Redelivered
              </TableHead>
              <TableHead className="@2xl:pl-6">Status</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {shown.map((consumer) => (
              <TableRow key={`${consumer.role || "consumer"}-${consumer.name}`}>
                <TableCell className="w-full py-2">
                  <span className="block font-mono text-code [overflow-wrap:anywhere]">{consumer.name}</span>
                  <span className="block text-caption text-muted-foreground [overflow-wrap:anywhere]">
                    {consumer.subject || "No subject"}
                    <span className="@2xl:hidden">{describeBacklog(consumer)}</span>
                  </span>
                  {consumer.error ? (
                    <span className="block text-small text-ink-secondary [overflow-wrap:anywhere]">
                      {consumer.error}
                    </span>
                  ) : null}
                </TableCell>
                <TableCell numeric className="@max-2xl:hidden">
                  {formatCount(consumer.pending_messages)}
                </TableCell>
                <TableCell numeric className="@max-2xl:hidden">
                  {formatCount(consumer.in_flight_messages)}
                </TableCell>
                <TableCell numeric className="@max-2xl:hidden">
                  {formatCount(consumer.redelivered_messages)}
                </TableCell>
                <TableCell className="@2xl:pl-6">
                  <Status tone={consumer.active ? "quiet" : "warn"}>{consumer.active ? "Active" : "Missing"}</Status>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      ) : null}
      {!showAll && shown.length < consumers.length ? (
        <Button type="button" variant="ghost" className="mt-2 -ml-3" onClick={() => setShowAll(true)}>
          {`Show ${plural(consumers.length - shown.length, "idle consumer")}`}
        </Button>
      ) : null}
    </AdminCard>
  );
}

/** The top of the page in shapes: the row of figures. */
function OverviewLoading() {
  return (
    <Loading label="Loading operations">
      <Skeleton className="h-30 w-full rounded-card" />
    </Loading>
  );
}

export function AdminOperations(props: AdminOperationsProps) {
  const { overview, issues, loadingOverview, loadingIssues, loadErrors, onRefresh } = props;
  const slowQueries = overview?.database?.top_queries?.slice(0, 3) ?? [];
  const waiting = loadingOverview || loadingIssues || props.loadingRuns;
  // When nothing arrived there is one problem, not one for each card.
  if (!overview && !waiting && loadErrors.overview && loadErrors.issues && loadErrors.runs) {
    return (
      <Card>
        <CardContent>
          <AdminLoadProblem
            title="Ultra couldn’t load Operations"
            details={loadErrors.overview}
            onRetry={onRefresh}
          />
        </CardContent>
      </Card>
    );
  }
  return (
    <>
      {loadErrors.overview && (overview || !loadingOverview) ? (
        <Card>
          <CardContent>
            <AdminLoadProblem
              title="Ultra couldn’t load the operations figures"
              details={loadErrors.overview}
              onRetry={onRefresh}
            />
          </CardContent>
        </Card>
      ) : null}
      {overview ? (
        <>
          <UsageCard buckets={overview.usage_last_24h ?? []} />
          <OverviewStats kpis={overview.kpis} />
        </>
      ) : loadErrors.overview && !loadingOverview ? null : (
        <OverviewLoading />
      )}

      <IssuesCard issues={issues} loading={loadingIssues} loadError={loadErrors.issues} onRetry={onRefresh} />
      <RunsCard {...props} />

      {overview ? (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <ActivityCard activity={overview.activity ?? []} />
            <ToolsCard tools={overview.tool_usage_7d ?? []} />
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <RuntimeCard runtime={overview.runtime} />
            <DatabaseCard database={overview.database} />
          </div>
          {slowQueries.length > 0 ? <SlowQueriesCard queries={slowQueries} /> : null}
          <QueueCard queue={overview.queue} />
        </>
      ) : null}
    </>
  );
}
