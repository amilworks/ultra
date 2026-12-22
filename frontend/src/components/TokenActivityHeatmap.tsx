import { useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";

import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { TokenUsageDailyPoint } from "@/types";

type HeatmapMode = "daily" | "weekly" | "cumulative";

const WEEKS = 26;
const MODES: { value: HeatmapMode; label: string }[] = [
  { value: "daily", label: "Daily" },
  { value: "weekly", label: "Weekly" },
  { value: "cumulative", label: "Cumulative" },
];

/* The day a mode's number belongs to, in words. */
const DAY_WORDS: Record<HeatmapMode, (day: string) => string> = {
  daily: (day) => day,
  weekly: (day) => `Week of ${day}`,
  cumulative: (day) => `By ${day}`,
};

/* Nothing is the grey of an empty track; the rest are four steps of the ramp for amounts. */
const LEVELS = [
  "bg-(--fill-1)",
  "bg-(--chart-seq-2)",
  "bg-(--chart-seq-4)",
  "bg-(--chart-seq-5)",
  "bg-(--chart-seq-7)",
];

const exactTokenFormatter = new Intl.NumberFormat();

const utcDayKey = (date: Date): string => date.toISOString().slice(0, 10);

const levelForRatio = (value: number, max: number): number => {
  if (value <= 0 || max <= 0) {
    return 0;
  }
  // The square root eases a very uneven spread of tokens into a calmer gradient.
  return Math.min(4, Math.max(1, Math.ceil(Math.sqrt(value / max) * 4)));
};

const formatDay = (key: string, options: Intl.DateTimeFormatOptions): string =>
  new Date(`${key}T00:00:00Z`).toLocaleDateString(undefined, { ...options, timeZone: "UTC" });

const formatExactTokens = (tokens: number): string => {
  const rounded = Math.round(tokens);
  return `${exactTokenFormatter.format(rounded)} token${rounded === 1 ? "" : "s"}`;
};

/** Every day of the last 26 weeks up to today, Sunday first, so seven days make a column. */
const recentDays = (): string[] => {
  const now = new Date();
  const cursor = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));
  const count = (WEEKS - 1) * 7 + cursor.getUTCDay() + 1;
  cursor.setUTCDate(cursor.getUTCDate() - (count - 1));
  return Array.from({ length: count }, () => {
    const key = utcDayKey(cursor);
    cursor.setUTCDate(cursor.getUTCDate() + 1);
    return key;
  });
};

/** A month is named over its first whole week, unless the next one would sit on top of it. */
const monthLabels = (days: string[]): Array<{ week: number; label: string }> => {
  const starts: Array<{ week: number; label: string }> = [];
  for (let week = 0; week < WEEKS; week += 1) {
    const day = days[week * 7];
    const before = week > 0 ? days[(week - 1) * 7] : "";
    if (day && day.slice(0, 7) !== before.slice(0, 7)) {
      starts.push({ week, label: formatDay(day, { month: "short" }) });
    }
  }
  return starts.filter(
    ({ week }, index) => (starts[index + 1]?.week ?? WEEKS) - week >= 3
  );
};

export function TokenActivityHeatmap({ daily }: { daily: TokenUsageDailyPoint[] }) {
  const [mode, setMode] = useState<HeatmapMode>("daily");
  // The day the pointer or the keyboard is on.
  const [active, setActive] = useState<number | null>(null);

  const days = useMemo(() => recentDays(), []);
  const months = useMemo(() => monthLabels(days), [days]);
  const values = useMemo(() => {
    const byDay = new Map(daily.map((point) => [point.day, Math.max(0, Number(point.total_tokens) || 0)]));
    const totals = days.map((day) => byDay.get(day) ?? 0);
    if (mode === "daily") {
      return totals;
    }
    if (mode === "weekly") {
      return totals.map((_, index) => {
        const start = index - (index % 7);
        return totals.slice(start, start + 7).reduce((sum, value) => sum + value, 0);
      });
    }
    let running = 0;
    return totals.map((value) => (running += value));
  }, [daily, days, mode]);

  const cells = useMemo(() => {
    const max = Math.max(0, ...values);
    return values.map((value, index) => (
      <span
        key={days[index]}
        data-index={index}
        data-level={levelForRatio(value, max)}
        className={cn("aspect-square rounded-mark", LEVELS[levelForRatio(value, max)])}
        style={{ gridRow: (index % 7) + 1, gridColumn: Math.floor(index / 7) + 1 }}
      />
    ));
  }, [days, values]);

  const describe = (index: number): { tokens: string; day: string } => {
    const key = days[mode === "weekly" ? index - (index % 7) : index];
    return {
      tokens: formatExactTokens(values[index]),
      day: DAY_WORDS[mode](formatDay(key, { month: "short", day: "numeric", year: "numeric" })),
    };
  };
  const lastDay = days.length - 1;
  const shown = active == null ? null : describe(active);
  const spoken = describe(active ?? lastDay);

  const indexUnder = (target: EventTarget): number | null => {
    const index = target instanceof HTMLElement ? target.dataset.index : undefined;
    return index == null ? null : Number(index);
  };

  const onPointerMove = (event: PointerEvent): void => {
    // A finger that is scrolling isn't pointing; a tap arrives as a click.
    if (event.pointerType !== "mouse") {
      return;
    }
    const index = indexUnder(event.target);
    if (index != null) {
      setActive(index);
    }
  };

  const onKeyDown = (event: KeyboardEvent): void => {
    const step: Record<string, number> = { ArrowLeft: -7, ArrowRight: 7, ArrowUp: -1, ArrowDown: 1 };
    const from = active ?? lastDay;
    let next: number;
    if (event.key in step) {
      next = from + step[event.key];
    } else if (event.key === "Home") {
      next = 0;
    } else if (event.key === "End") {
      next = lastDay;
    } else {
      return;
    }
    event.preventDefault();
    if (next >= 0 && next <= lastDay) {
      setActive(next);
    }
  };

  return (
    <div className="@container grid gap-3">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <h3 className="text-action">Last 26 weeks</h3>
        <ToggleGroup
          type="single"
          value={mode}
          onValueChange={(value) => {
            if (value) {
              setMode(value as HeatmapMode);
            }
          }}
          aria-label="Count tokens"
        >
          {MODES.map((option) => (
            <ToggleGroupItem key={option.value} value={option.value}>
              {option.label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </div>

      <div
        aria-hidden="true"
        className="grid grid-cols-[repeat(26,minmax(0,1fr))] gap-x-0.5 text-caption text-muted-foreground @lg:gap-x-1"
      >
        {months.map(({ week, label }) => (
          <span key={week} className="w-0 whitespace-nowrap" style={{ gridColumn: week + 1 }}>
            {label}
          </span>
        ))}
      </div>

      {/* One stop for the keyboard: the arrows walk the days, and the day is read out as the value. */}
      <TooltipProvider>
        <div
          role="slider"
          tabIndex={0}
          aria-label="Token activity"
          aria-readonly="true"
          aria-valuemin={0}
          aria-valuemax={lastDay}
          aria-valuenow={active ?? lastDay}
          aria-valuetext={`${spoken.day}: ${spoken.tokens}`}
          className="-mt-2 grid grid-cols-[repeat(26,minmax(0,1fr))] gap-0.5 rounded-mark @lg:gap-1 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-solid"
          onPointerMove={onPointerMove}
          onPointerLeave={(event) => {
            if (event.pointerType === "mouse") {
              setActive(null);
            }
          }}
          onClick={(event) => setActive(indexUnder(event.target))}
          onKeyDown={onKeyDown}
          onFocus={(event) => {
            if (event.currentTarget.matches(":focus-visible")) {
              setActive((current) => current ?? lastDay);
            }
          }}
          onBlur={() => setActive(null)}
        >
          {cells}
          {active != null && shown ? (
            <Tooltip key={active} open>
              <TooltipTrigger asChild>
                <span
                  className="pointer-events-none rounded-mark outline-2 outline-offset-1 outline-line-strong outline-solid"
                  style={{ gridRow: (active % 7) + 1, gridColumn: Math.floor(active / 7) + 1 }}
                />
              </TooltipTrigger>
              <TooltipContent
                className="max-w-none whitespace-nowrap tabular-nums"
                // The tip takes the first Escape, so it goes with it. The next one reaches the dialog.
                onEscapeKeyDown={() => setActive(null)}
              >
                <span className="font-medium">{shown.tokens}</span>
                <span className="text-ink-secondary">{shown.day}</span>
              </TooltipContent>
            </Tooltip>
          ) : null}
        </div>
      </TooltipProvider>

      <div aria-hidden="true" className="flex items-center justify-end gap-1 text-caption text-muted-foreground">
        <span className="mr-1">Less</span>
        {LEVELS.map((level) => (
          <span key={level} className={cn("size-3 rounded-mark", level)} />
        ))}
        <span className="ml-1">More</span>
      </div>
    </div>
  );
}
