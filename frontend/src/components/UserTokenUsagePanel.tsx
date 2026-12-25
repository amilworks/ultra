import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Loading } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { Stat, Stats } from "@/components/ui/stats";
import { formatDurationSeconds, formatTokens } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { TokenUsageResponse } from "@/types";
import { TokenActivityHeatmap } from "./TokenActivityHeatmap";

type UsagePanelDensity = "default" | "compact";

export type UserTokenUsagePanelProps = {
  tokenUsage: TokenUsageResponse | null;
  loading?: boolean;
  error?: string | null;
  onRetry: () => void;
  className?: string;
  /** `compact` for a dialog, where the parts stand closer. */
  density?: UsagePanelDensity;
};

const formatDays = (days: number): string => `${days} day${days === 1 ? "" : "s"}`;

/** The two parts of the panel in shapes, at the size they arrive in. */
function UsageLoading() {
  return (
    <Loading label="Loading your usage" className="gap-6">
      <Skeleton className="h-44 w-full rounded-card @lg:h-24" />
      <Skeleton className="h-40 w-full rounded-card @lg:h-60" />
    </Loading>
  );
}

export function UserTokenUsagePanel({
  tokenUsage,
  loading = false,
  error = null,
  onRetry,
  className,
  density = "default",
}: UserTokenUsagePanelProps) {
  const summary = tokenUsage?.summary;
  return (
    <section
      className={cn("@container grid min-w-0", density === "compact" ? "gap-5" : "gap-6", className)}
    >
      {/* On a phone the open tab already says it. */}
      <h2 className="border-b border-line pb-5 text-heading max-md:sr-only">Usage</h2>
      {loading && !tokenUsage ? (
        <UsageLoading />
      ) : error ? (
        <Problem
          title="Couldn’t load your usage"
          details={error}
          actions={
            <Button type="button" variant="outline" onClick={onRetry}>
              Try again
            </Button>
          }
        />
      ) : tokenUsage && summary && summary.lifetime_total_tokens > 0 ? (
        <>
          {/* It stands on a dialog, which in Night has the card's own ground, so its edge is a hairline. */}
          <Stats className="grid-cols-2 border-line @lg:grid-cols-4">
            <Stat label="Lifetime tokens" value={formatTokens(summary.lifetime_total_tokens)}>
              Across all runs
            </Stat>
            <Stat label="Peak day" value={formatTokens(summary.peak_daily_total)}>
              Tokens in one day
            </Stat>
            <Stat label="Longest task" value={formatDurationSeconds(summary.longest_task_seconds)}>
              From start to answer
            </Stat>
            <Stat label="Current streak" value={formatDays(summary.current_streak_days)}>
              {`Longest ${formatDays(summary.longest_streak_days)}`}
            </Stat>
          </Stats>
          <TokenActivityHeatmap daily={tokenUsage.daily} />
        </>
      ) : (
        <EmptyState headingLevel="h3" title="No tokens used yet">Each run you start is counted here.</EmptyState>
      )}
    </section>
  );
}
