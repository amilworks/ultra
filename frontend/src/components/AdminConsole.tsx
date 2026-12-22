import { useRef, useState } from "react";
import { RefreshCw } from "lucide-react";

import { ScreenHeader, usePhoneForm } from "@/components/layout/ScreenHeader";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useActionFocus } from "@/hooks/use-action-focus";
import type { AdminMetricsResponse } from "../types";
import { AdminOperations, type AdminOperationsProps } from "./AdminOperations";
import { AdminPlatformValue } from "./AdminPlatformValue";
import { AdminUsers, type AdminUsersProps } from "./AdminUsers";

type AdminConsoleProps = Omit<AdminOperationsProps, "onRefresh" | "runRequeueingById"> &
  Omit<AdminUsersProps, "onRefresh" | "userDeletingById" | "userUpdatingById"> & {
    metrics: AdminMetricsResponse | null;
    loadingMetrics: boolean;
    metricsRangeDays: number;
    onMetricsRangeDaysChange: (days: number) => void;
    runRequeueingById?: Record<string, boolean>;
    userDeletingById?: Record<string, boolean>;
    userUpdatingById?: Record<string, boolean>;
    onRefreshAll: () => void;
  };

type AdminPage = "platform" | "operations" | "users";

const PAGES: Array<{ id: AdminPage; label: string }> = [
  { id: "platform", label: "Platform value" },
  { id: "operations", label: "Operations" },
  { id: "users", label: "Users" },
];

const PERIODS = [
  { value: "30", label: "Last 30 days" },
  { value: "90", label: "Last 90 days" },
  { value: "180", label: "Last 180 days" },
  { value: "365", label: "Last 365 days" },
];

const NOTHING: Record<string, boolean> = {};

export function AdminConsole({
  metrics,
  loadingMetrics,
  metricsRangeDays,
  onMetricsRangeDaysChange,
  runRequeueingById = NOTHING,
  userDeletingById = NOTHING,
  userUpdatingById = NOTHING,
  onRefreshAll,
  ...props
}: AdminConsoleProps) {
  const [page, setPage] = useState<AdminPage>("platform");
  const isPhone = usePhoneForm();
  const loading =
    loadingMetrics ||
    props.loadingOverview ||
    props.loadingUsers ||
    props.loadingRuns ||
    props.loadingIssues ||
    props.loadingOrganizations;

  // Still focusable while it works, so the keyboard doesn't lose its place.
  const refreshRef = useRef<HTMLButtonElement>(null);
  const refresh = {
    ref: refreshRef,
    "aria-disabled": loading || undefined,
    onClick: () => {
      if (!loading) {
        onRefreshAll();
      }
    },
  };

  // "Try again" leaves with its problem. Refresh does the same and is always there.
  const startedBy = useActionFocus(loading, () => refreshRef.current);
  const retry = () => {
    startedBy();
    onRefreshAll();
  };

  const period = (className?: string) => (
    <Select
      value={String(metricsRangeDays)}
      onValueChange={(value) => onMetricsRangeDaysChange(Number(value))}
    >
      <SelectTrigger aria-label="Period" className={className}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {PERIODS.map((option) => (
          <SelectItem key={option.value} value={option.value}>
            {option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );

  return (
    // The scroll padding keeps the focus ring whole on what the browser brings to an edge.
    <section
      className="@container min-h-0 flex-1 scroll-py-2 overflow-y-auto px-(--gutter) pb-8"
      aria-busy={loading || undefined}
    >
      <ScreenHeader
        title="Admin"
        actions={
          <>
            {page === "platform" ? period("min-w-36") : null}
            <Button type="button" variant="secondary" {...refresh}>
              <RefreshCw aria-hidden="true" />
              Refresh
            </Button>
          </>
        }
        phoneAction={
          <Button type="button" variant="ghost" size="icon-lg" aria-label="Refresh" {...refresh}>
            <RefreshCw aria-hidden="true" />
          </Button>
        }
      />
      <Tabs value={page} onValueChange={(value) => setPage(value as AdminPage)}>
        <TabsList
          aria-label="Admin pages"
          className="max-md:-mx-(--gutter) max-md:w-auto max-md:px-(--gutter)"
        >
          {PAGES.map((entry) => (
            <TabsTrigger key={entry.id} value={entry.id}>
              {entry.label}
            </TabsTrigger>
          ))}
        </TabsList>

        <TabsContent value="platform" className="mt-(--lead) grid gap-4">
          {isPhone ? period("w-full") : null}
          <AdminPlatformValue
            metrics={metrics}
            loading={loadingMetrics}
            loadError={props.loadErrors.metrics}
            onRetry={retry}
          />
        </TabsContent>

        <TabsContent value="operations" className="mt-(--lead) grid gap-4">
          <AdminOperations {...props} runRequeueingById={runRequeueingById} onRefresh={retry} />
        </TabsContent>

        <TabsContent value="users" className="mt-(--lead) grid gap-4">
          <AdminUsers
            {...props}
            userDeletingById={userDeletingById}
            userUpdatingById={userUpdatingById}
            onRefresh={retry}
          />
        </TabsContent>
      </Tabs>
    </section>
  );
}
