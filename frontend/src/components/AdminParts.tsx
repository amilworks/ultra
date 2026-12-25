import { useRef, useState, type ComponentProps, type MouseEvent, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableRow } from "@/components/ui/table";
import { useActionFocus } from "@/hooks/use-action-focus";
import { cn } from "@/lib/utils";

/* The pieces Admin's three pages share. */

/** What Admin loads, each by itself, so one part can fail and the others still show. */
export type AdminLoadPart = "overview" | "metrics" | "organizations" | "users" | "runs" | "issues";
export type AdminLoadErrors = Partial<Record<AdminLoadPart, string | null>>;

/** Something an admin asked for that didn't happen. `subject` is the run, account or chat it was about. */
export type AdminActionError = { subject: string; title: string; detail: string };

/** A heading that says what is shown, one line that says how it is counted, and the thing itself. */
export function AdminCard({
  title,
  note,
  aside,
  action,
  className,
  children,
}: {
  title: string;
  note?: ReactNode;
  /** A word or a number at the end of the heading's line. */
  aside?: ReactNode;
  /** A button at the end of the heading. */
  action?: ReactNode;
  className?: string;
  children?: ReactNode;
}) {
  return (
    <Card className={className}>
      <CardHeader className="grid-cols-[minmax(0,1fr)_auto] gap-x-3">
        <CardTitle role="heading" aria-level={2}>
          {title}
        </CardTitle>
        {aside ? (
          <div className="pt-0.5 text-right text-body whitespace-nowrap text-muted-foreground tabular-nums">
            {aside}
          </div>
        ) : null}
        {action ? <div className="row-span-2">{action}</div> : null}
        {note ? <CardDescription className={cn(!action && "col-span-full")}>{note}</CardDescription> : null}
      </CardHeader>
      {children ? <CardContent>{children}</CardContent> : null}
    </Card>
  );
}

/** Stands where a chart would be, at the chart's own height, so an empty period never draws an empty frame. */
export function NoData({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <p className={cn("grid place-items-center text-center text-body text-muted-foreground", className)}>
      {children}
    </p>
  );
}

/** A line ends in a dot, with the ground showing round it. With one point the dot is all there is to see. */
export function EndDot({
  last,
  index,
  cx,
  cy,
  stroke,
}: {
  last: number;
  /** Recharts fills these in for each point. */
  index?: number;
  cx?: number;
  cy?: number;
  stroke?: string;
}) {
  return index === last && cx != null && cy != null ? (
    <circle cx={cx} cy={cy} r={5} fill={stroke} stroke="var(--card)" strokeWidth={2} />
  ) : (
    <g />
  );
}

export type AdminFact = {
  label: string;
  value: ReactNode;
  /** A subject, a stream or an id. */
  code?: boolean;
  className?: string;
};

/** Small facts in columns: a quiet name over its value. */
export function AdminFacts({ facts, className }: { facts: AdminFact[]; className?: string }) {
  return (
    <dl className={cn("grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] gap-x-4 gap-y-3", className)}>
      {facts.map((fact) => (
        <div key={fact.label} className={cn("min-w-0", fact.className)}>
          <dt className="text-caption text-muted-foreground">{fact.label}</dt>
          <dd
            className={cn(
              "text-foreground tabular-nums [overflow-wrap:anywhere]",
              fact.code ? "font-mono text-code" : "text-body"
            )}
          >
            {fact.value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** Amounts of one kind as bars: the name and the number in ink, the bar in the first series colour. */
export function AdminBars({
  bars,
}: {
  bars: Array<{ label: string; value: ReactNode; detail?: ReactNode; share: number; code?: boolean }>;
}) {
  return (
    <dl className="grid gap-3">
      {bars.map((bar) => (
        <div key={bar.label} className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-3 gap-y-1">
          <dt className={cn("truncate", bar.code ? "font-mono text-code" : "text-body")}>{bar.label}</dt>
          <dd className="text-body tabular-nums">
            {bar.value}
            {bar.detail ? <span className="text-caption text-muted-foreground"> {bar.detail}</span> : null}
          </dd>
          <dd aria-hidden="true" className="col-span-full h-2.5 overflow-hidden rounded-pill bg-(--fill-1)">
            {bar.share > 0 ? (
              // Two percent is the least that still reads as a bar.
              <div className="h-full rounded-pill bg-chart-1" style={{ width: `${Math.min(100, Math.max(2, bar.share))}%` }} />
            ) : null}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** One part of Admin that didn't load. It stands where that part would be, or, when `stale`, over the rows
    it had before, and says so: nobody may take those for the answer. */
export function AdminLoadProblem({
  title,
  details,
  onRetry,
  stale = false,
  className,
}: {
  title: string;
  details: string;
  onRetry: () => void;
  stale?: boolean;
  className?: string;
}) {
  return (
    <Problem
      className={cn(stale && "pt-2 pb-4", className)}
      title={title}
      details={details}
      actions={
        <Button type="button" variant="outline" onClick={onRetry}>
          Try again
        </Button>
      }
    >
      {stale ? "The list below is the last one that loaded." : null}
    </Problem>
  );
}

/** The shape of a table on its way. */
export function TableSkeleton({ rows = 4 }: { rows?: number }) {
  return (
    <div aria-hidden="true">
      {Array.from({ length: rows }, (_, row) => (
        <div key={row} className="flex h-(--control-lg) items-center gap-4 border-b border-line last:border-0">
          <Skeleton className="h-3.5 w-2/5" />
          <Skeleton className="h-3.5 w-1/5" />
          <Skeleton className="ml-auto h-3.5 w-16" />
        </div>
      ))}
    </div>
  );
}

/** A table whose rows open. The words stand 12 in from the row's fill, as they do in the search box above it. */
export function OpenTable({ className, ...props }: ComponentProps<typeof Table>) {
  return <Table className={cn("[&_tr>:first-child]:pl-3 [&_tr>:last-child]:pr-3", className)} {...props} />;
}

/**
 * A row that opens. The whole row answers the pointer; the button in its first cell is what the keyboard
 * finds, and its click bubbles up here, so there is one way in.
 */
export function OpenRow({
  open,
  onToggle,
  className,
  ...props
}: Omit<ComponentProps<typeof TableRow>, "onToggle"> & { open: boolean; onToggle: () => void }) {
  const toggle = (event: MouseEvent<HTMLTableRowElement>) => {
    // Dragging over an id to copy it is not a click on the row.
    if (event.detail > 0 && window.getSelection()?.isCollapsed === false) {
      return;
    }
    onToggle();
  };
  return (
    <TableRow interactive onClick={toggle} className={cn("group/open", open && "border-0", className)} {...props} />
  );
}

/** The name of a row that opens, with an optional second line under it. */
export function OpenRowName({
  open,
  controls,
  name,
  children,
}: {
  open: boolean;
  controls: string;
  name: string;
  children?: ReactNode;
}) {
  return (
    <Button
      type="button"
      variant="link"
      aria-expanded={open}
      aria-controls={open ? controls : undefined}
      className="h-auto min-h-(--control-lg) w-full min-w-0 shrink justify-start rounded-row px-0 py-1.5 text-left whitespace-normal hover:no-underline focus-visible:-outline-offset-2"
    >
      <ChevronRight
        aria-hidden="true"
        className={cn(
          "text-ink-secondary transition-transform duration-(--motion-geometry) motion-reduce:transition-none",
          open && "rotate-90"
        )}
      />
      <span className="grid min-w-0 flex-1">
        <span className="line-clamp-2 [overflow-wrap:anywhere]">{name}</span>
        {children}
      </span>
    </Button>
  );
}

/**
 * What was done to a row often takes its button away. The focus then goes to the name of that row, which is
 * marked with `data-row`, or to `instead` where the whole row is gone. Call what this returns with the row when
 * the action starts.
 */
export function useRowActionFocus(
  busyById: Record<string, boolean>[],
  instead?: () => HTMLElement | null
) {
  const row = useRef("");
  const startedBy = useActionFocus(
    busyById.some((rows) => Object.values(rows).some(Boolean)),
    () =>
      document.querySelector<HTMLElement>(`[data-row="${CSS.escape(row.current)}"] button`) ??
      instead?.() ??
      null
  );
  return (id: string) => {
    row.current = id;
    startedBy();
  };
}

/** A button that asks first. The question says what will happen; the keyboard comes back to the button. */
export function ConfirmButton({
  question,
  consequence,
  confirmLabel,
  onConfirm,
  disabled,
  children,
  ...props
}: Omit<ComponentProps<typeof Button>, "onClick"> & {
  question: string;
  consequence: string;
  confirmLabel: string;
  onConfirm: () => void;
}) {
  const [asking, setAsking] = useState(false);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const startedBy = useActionFocus(Boolean(disabled));
  return (
    <>
      <Button ref={buttonRef} type="button" disabled={disabled} onClick={() => setAsking(true)} {...props}>
        {children}
      </Button>
      <AlertDialog open={asking} onOpenChange={setAsking}>
        <AlertDialogContent
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            buttonRef.current?.focus();
          }}
        >
          <AlertDialogHeader>
            <AlertDialogTitle>{question}</AlertDialogTitle>
            <AlertDialogDescription>{consequence}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                startedBy(buttonRef.current);
                onConfirm();
              }}
            >
              {confirmLabel}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
