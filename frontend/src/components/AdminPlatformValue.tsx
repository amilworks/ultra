import { useMemo } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";

import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { EmptyState } from "@/components/ui/empty-state";
import { Loading } from "@/components/ui/loading";
import { Skeleton } from "@/components/ui/skeleton";
import { Stat, Stats } from "@/components/ui/stats";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cn } from "@/lib/utils";
import type { AdminMetricRetention, AdminMetricsResponse } from "../types";
import { AdminBars, AdminCard, AdminFacts, AdminLoadProblem, EndDot, NoData } from "./AdminParts";
import { countSteps } from "./admin-format";

type AdminPlatformValueProps = {
  metrics: AdminMetricsResponse | null;
  loading: boolean;
  /** The raw message of a load that failed. */
  loadError?: string | null;
  onRetry?: () => void;
};

const integerFormatter = new Intl.NumberFormat("en-US");
const compactFormatter = new Intl.NumberFormat("en-US", {
  notation: "compact",
  maximumFractionDigits: 1,
});

const formatInt = (value: number | null | undefined): string =>
  value == null ? "—" : integerFormatter.format(Math.round(value));

const formatCompact = (value: number | null | undefined): string =>
  value == null ? "—" : compactFormatter.format(value);

const formatPct = (value: number | null | undefined): string =>
  value == null ? "—" : `${Math.round(value)}%`;

const formatCurrency = (value: number | null | undefined, currency: string): string => {
  if (value == null) {
    return "—";
  }
  const digits = Math.abs(value) >= 100 ? 0 : value < 1 ? 3 : 2;
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: currency || "USD",
    maximumFractionDigits: digits,
  }).format(value);
};

const formatDay = (iso: string): string => {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
};

/* Retention steps. The number in a cell keeps 4.5:1 on every one of them in both themes: ink on the first
   three of the ramp, the ink's own ground on the last three. Step 4 is left out because in Night no ink
   reads on it, and zero is the grey of an empty track, so an empty table looks empty. */
const RETENTION_STEPS: Array<{ from: number; className: string }> = [
  { from: 90, className: "bg-(--chart-seq-7) text-on-ink" },
  { from: 65, className: "bg-(--chart-seq-6) text-on-ink" },
  { from: 50, className: "bg-(--chart-seq-5) text-on-ink" },
  { from: 35, className: "bg-(--chart-seq-3) text-foreground" },
  { from: 20, className: "bg-(--chart-seq-2) text-foreground" },
  { from: 1, className: "bg-(--chart-seq-1) text-foreground" },
];
const retentionClass = (pct: number): string =>
  RETENTION_STEPS.find((step) => pct >= step.from)?.className ?? "bg-(--fill-1) text-ink-secondary";

const northStarConfig = {
  value: { label: "Researchers", color: "var(--chart-1)" },
};

const powerCurveConfig = {
  users: { label: "People" },
};

const tokensConfig = {
  total_tokens: { label: "Tokens", color: "var(--chart-1)" },
};

/* A percentage of a small number is noise (1 to 2 reads as "+100%"), so the change is a count until there
   is enough behind it. */
function northStarChange(current: number, previous: number, deltaPct: number | null): string | null {
  if (deltaPct == null) {
    return null;
  }
  const diff = current - previous;
  if (diff === 0) {
    return "No change vs last week";
  }
  const sign = diff > 0 ? "+" : "−";
  return previous < 10
    ? `${sign}${Math.abs(diff)} vs last week`
    : `${sign}${Math.abs(Math.round(deltaPct))}% vs last week`;
}

/** At most five, evenly apart and counted back from this week, so the last one is always named. They fit on a phone. */
const evenTicks = (labels: string[]): string[] => {
  const step = Math.max(1, Math.ceil((labels.length - 1) / 4));
  return labels.filter((_, index) => (labels.length - 1 - index) % step === 0);
};

/** A rate that can't be worked out yet says so, on the line where the number will be. */
function RateStat({ label, pct, children }: { label: string; pct: number | null; children: string }) {
  return (
    <Stat
      label={label}
      value={
        pct == null ? (
          <span className="block text-body leading-8 tracking-normal text-muted-foreground">No data yet</span>
        ) : (
          formatPct(pct)
        )
      }
    >
      {children}
    </Stat>
  );
}

function RetentionTable({ retention }: { retention: AdminMetricRetention }) {
  const periods = Array.from({ length: retention.max_periods }, (_, index) => index);
  return (
    <div className="-m-1 overflow-x-auto">
      <table className="w-full table-fixed border-separate border-spacing-1 text-caption">
        <caption className="sr-only">Weekly retention by signup cohort, in percent</caption>
        <colgroup>
          <col className="w-14 @lg:w-16" />
          <col className="w-14" />
          {/* Wide enough for "100"; past the card's edge the table scrolls by itself. */}
          <col span={retention.max_periods} className="w-9 @lg:w-auto" />
        </colgroup>
        <thead className="text-muted-foreground">
          <tr>
            <th scope="col" className="text-left font-normal">
              Cohort
            </th>
            <th scope="col" className="pr-3 text-right font-normal">
              People
            </th>
            {periods.map((period) => (
              <th key={period} scope="col" className="text-center font-normal">
                {`W${period}`}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {retention.cohorts.map((cohort) => (
            <tr key={cohort.cohort_start}>
              <th scope="row" className="text-left font-normal whitespace-nowrap text-muted-foreground">
                {formatDay(cohort.cohort_start)}
              </th>
              <td className="pr-3 text-right text-muted-foreground tabular-nums">{formatInt(cohort.size)}</td>
              {periods.map((period) => {
                const value = cohort.values_pct[period];
                const pct = value == null ? null : Math.round(value);
                return (
                  <td
                    key={period}
                    className={cn(
                      "h-(--control-sm) rounded-inset text-center tabular-nums",
                      pct == null ? "text-muted-foreground" : retentionClass(pct)
                    )}
                  >
                    {pct ?? "·"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The page in shapes, in the places the figures will take. */
function PlatformValueLoading() {
  return (
    <Loading label="Loading platform value" className="gap-4">
      <Card>
        <CardHeader className="gap-2">
          <Skeleton className="h-4 w-2/5" />
          <Skeleton className="h-3.5 w-3/5" />
        </CardHeader>
        <CardContent>
          <Skeleton className="h-30 w-full" />
        </CardContent>
      </Card>
      <Skeleton className="h-30 w-full rounded-card" />
      <Card>
        <CardHeader className="gap-2">
          <Skeleton className="h-4 w-1/3" />
          <Skeleton className="h-3.5 w-1/2" />
        </CardHeader>
        <CardContent>
          <Skeleton className="h-24 w-full" />
        </CardContent>
      </Card>
    </Loading>
  );
}

export function AdminPlatformValue({
  metrics,
  loading,
  loadError = null,
  onRetry = () => undefined,
}: AdminPlatformValueProps) {
  const northStarSeries = useMemo(
    () =>
      (metrics?.north_star.weekly ?? []).map((point) => ({
        week: formatDay(point.week_start),
        value: point.value,
      })),
    [metrics]
  );

  const powerSeries = useMemo(() => {
    const curve = metrics?.power_user_curve;
    return (curve?.buckets ?? []).map((bucket) => ({
      days: bucket.days_active,
      users: bucket.users,
      fill: bucket.days_active >= (curve?.power_user_threshold ?? 0) ? "var(--chart-1)" : "var(--chart-8)",
    }));
  }, [metrics]);

  const tokensByDay = useMemo(
    () =>
      (metrics?.cost.daily ?? []).map((row) => ({
        day: formatDay(row.day),
        total_tokens: row.total_tokens,
      })),
    [metrics]
  );

  const problem = loadError ? (
    <Card>
      <CardContent>
        <AdminLoadProblem
          title="Ultra couldn’t load the platform figures"
          details={loadError}
          onRetry={onRetry}
        />
      </CardContent>
    </Card>
  ) : null;

  if (!metrics) {
    return problem && !loading ? problem : <PlatformValueLoading />;
  }

  if (!metrics.available) {
    return (
      <Card>
        <EmptyState title="Value metrics need the Postgres store">
          This deployment keeps its data in memory. Operations still shows what is running.
        </EmptyState>
      </Card>
    );
  }

  const {
    north_star: northStar,
    kpis,
    retention_cohorts: retention,
    power_user_curve: power,
    activation_funnel: funnel,
    cost,
  } = metrics;
  const change = northStarChange(northStar.current_week, northStar.previous_week, northStar.delta_pct);
  const usefulRate = kpis.useful_run_rate_pct;
  const weekEnds = powerSeries.map((point) => point.days).filter((days) => days % 7 === 0);

  return (
    <>
      {problem}
      <AdminCard title="Researchers with a useful run, by week" note={northStar.definition} aside={change}>
        <div className="flex gap-6 @max-xl:flex-col @max-xl:gap-4">
          <div className="shrink-0 @xl:w-35">
            <p className="text-figure text-foreground">{formatInt(northStar.current_week)}</p>
            <p className="mt-1 text-caption text-muted-foreground">
              this week · {formatInt(northStar.previous_week)} last week
            </p>
          </div>
          {northStarSeries.some((point) => point.value > 0) ? (
            <ChartContainer config={northStarConfig} className="aspect-auto h-30 min-w-0 @xl:flex-1">
              <LineChart aria-label="Researchers with a useful run, by week" data={northStarSeries} margin={{ top: 8, right: 20, bottom: 0, left: 20 }}>
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="week"
                  tickLine={false}
                  tickMargin={8}
                  ticks={evenTicks(northStarSeries.map((point) => point.week))}
                  interval={0}
                />
                <YAxis hide allowDecimals={false} domain={[0, "dataMax"]} />
                <ChartTooltip content={<ChartTooltipContent indicator="line" />} />
                <Line
                  type="monotone"
                  dataKey="value"
                  stroke="var(--color-value)"
                  strokeWidth={2}
                  dot={<EndDot last={northStarSeries.length - 1} />}
                  isAnimationActive={false}
                />
              </LineChart>
            </ChartContainer>
          ) : (
            <NoData className="h-30 min-w-0 @xl:flex-1">
              {kpis.total_runs > 0 ? "No useful runs in this period" : "No runs in this period"}
            </NoData>
          )}
        </div>
      </AdminCard>

      <Stats className="grid-cols-2 @md:grid-cols-3 @4xl:grid-cols-6">
        <RateStat label="Activation rate" pct={kpis.activation_rate_pct}>
          {`New users with a useful run within ${kpis.activation_window_days} days`}
        </RateStat>
        <RateStat label="Stickiness" pct={kpis.stickiness_pct}>
          {`${formatInt(kpis.wau)} weekly of ${formatInt(kpis.mau)} monthly active`}
        </RateStat>
        <RateStat label="Week-4 retention" pct={kpis.week4_retention_pct}>
          Still active 4 weeks after signup
        </RateStat>
        <Stat label="New researchers" value={formatInt(kpis.new_users)}>
          Signed up in this period
        </Stat>
        <Stat label="Useful runs" value={formatInt(kpis.useful_runs)}>
          {`of ${formatInt(kpis.total_runs)} runs${usefulRate != null ? ` · ${formatPct(usefulRate)} useful` : ""}`}
        </Stat>
        <Stat label="Total tokens" value={formatCompact(cost.total_tokens)}>
          AI tokens used across all users
        </Stat>
      </Stats>

      <AdminCard
        title="Weekly retention by signup cohort"
        note="Each row is the people who joined in one week. The cells are the percent of them who came back in each week after."
      >
        {retention.cohorts.length === 0 ? (
          <NoData className="h-24">No one joined in this period</NoData>
        ) : (
          <RetentionTable retention={retention} />
        )}
      </AdminCard>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,5fr)_minmax(0,3fr)]">
        <AdminCard
          title="Power-user curve"
          note={`Days active in the last ${power.window_days}. A rise at the right is a committed core.`}
          aside={power.total_users > 0 ? `${formatPct(power.power_user_share_pct)} near-daily` : null}
        >
          {power.total_users === 0 ? (
            <NoData className="h-30">{`No one was active in the last ${power.window_days} days`}</NoData>
          ) : (
            <>
              <ChartContainer config={powerCurveConfig} className="aspect-auto h-55 w-full">
                <BarChart aria-label="Power-user curve" data={powerSeries} margin={{ top: 8, right: 4, bottom: 0, left: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis
                    dataKey="days"
                    tickLine={false}
                    tickMargin={8}
                    ticks={[1, ...weekEnds]}
                    interval={0}
                  />
                  <YAxis
                    width="auto"
                    tickLine={false}
                    axisLine={false}
                    allowDecimals={false}
                    tickCount={countSteps(powerSeries.map((point) => point.users))}
                  />
                  <ChartTooltip
                    content={
                      <ChartTooltipContent
                        labelFormatter={(_, payload) => {
                          const days = Number(payload[0]?.payload?.days ?? 0);
                          return `${days} ${days === 1 ? "day" : "days"} active`;
                        }}
                      />
                    }
                  />
                  <Bar dataKey="users" maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ChartContainer>
              <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-caption text-ink-secondary">
                <span className="inline-flex items-center gap-2">
                  <span aria-hidden="true" className="size-2 rounded-pill bg-chart-8" />
                  {`Under ${power.power_user_threshold} days`}
                </span>
                <span className="inline-flex items-center gap-2">
                  <span aria-hidden="true" className="size-2 rounded-pill bg-chart-1" />
                  {`${power.power_user_threshold} days or more`}
                </span>
              </div>
            </>
          )}
        </AdminCard>

        <AdminCard
          title="New-user activation funnel"
          note="Where new researchers drop off on the way to value."
        >
          {funnel.length === 0 ? (
            <NoData className="h-24">No one joined in this period</NoData>
          ) : (
            <AdminBars
              bars={funnel.map((stage) => ({
                label: stage.stage,
                value: formatInt(stage.users),
                detail: stage.of_previous_pct == null ? null : formatPct(stage.of_previous_pct),
                share: stage.of_top_pct ?? 0,
              }))}
            />
          )}
        </AdminCard>
      </div>

      <AdminCard
        title="AI usage and cost"
        note={
          cost.priced
            ? "Tokens by day, at the prices set for each model."
            : "Tokens by day. Add model prices to see what they cost."
        }
      >
        <div className="grid gap-4">
          <AdminFacts
            facts={[
              ...(cost.tokens_per_useful_run != null
                ? [{ label: "Tokens for each useful run", value: formatCompact(cost.tokens_per_useful_run) }]
                : []),
              ...(cost.priced
                ? [
                    { label: "Total cost", value: formatCurrency(cost.total_cost, cost.currency) },
                    { label: "Cost for each useful run", value: formatCurrency(cost.cost_per_useful_run, cost.currency) },
                  ]
                : []),
            ]}
          />
          {tokensByDay.some((row) => row.total_tokens > 0) ? (
            <ChartContainer config={tokensConfig} className="aspect-auto h-40 w-full">
              <BarChart aria-label="Tokens by day" data={tokensByDay} margin={{ top: 8, right: 0, bottom: 0, left: 0 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="day" tickLine={false} tickMargin={8} minTickGap={32} interval="equidistantPreserveStart" />
                <YAxis
                  width="auto"
                  tickLine={false}
                  axisLine={false}
                  tickFormatter={(value) => formatCompact(Number(value))}
                />
                <ChartTooltip content={<ChartTooltipContent />} />
                <Bar
                  dataKey="total_tokens"
                  fill="var(--color-total_tokens)"
                  maxBarSize={24}
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ChartContainer>
          ) : (
            <NoData className="h-30">No tokens used in this period</NoData>
          )}

          {cost.by_model.length > 0 ? (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Model</TableHead>
                  <TableHead numeric>Tokens</TableHead>
                  <TableHead numeric>Runs</TableHead>
                  {cost.priced ? <TableHead numeric>Cost</TableHead> : null}
                </TableRow>
              </TableHeader>
              <TableBody>
                {cost.by_model.slice(0, 6).map((model) => (
                  <TableRow key={model.model}>
                    <TableCell className="font-mono text-code [overflow-wrap:anywhere]">{model.model}</TableCell>
                    <TableCell numeric>{formatCompact(model.total_tokens)}</TableCell>
                    <TableCell numeric>{formatInt(model.runs)}</TableCell>
                    {cost.priced ? (
                      <TableCell numeric>
                        {model.priced ? formatCurrency(model.cost, cost.currency) : "—"}
                      </TableCell>
                    ) : null}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          ) : null}

          {cost.unpriced_models.length > 0 ? (
            <p className="text-caption text-muted-foreground [overflow-wrap:anywhere]">
              No price configured for: {cost.unpriced_models.join(", ")}.
            </p>
          ) : null}
        </div>
      </AdminCard>
    </>
  );
}
