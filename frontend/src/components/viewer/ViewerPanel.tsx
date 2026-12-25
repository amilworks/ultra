import { useId, useState, type ComponentProps, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";

/* The panel beside the picture, where the controls for the data are. One group per question, one row or one
   slider per control, so every viewer reads the same. */

export function ViewerPanel({ className, ...props }: ComponentProps<"aside">) {
  return <aside className={cn("viewer-panel", className)} {...props} />;
}

export function ViewerPanelGroup({
  title,
  action,
  className,
  children,
  ...props
}: Omit<ComponentProps<"section">, "title"> & { title: string; action?: ReactNode }) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className={cn("grid min-w-0 gap-2", className)} {...props}>
      <div className="flex min-h-(--control-in) items-center justify-between gap-2">
        <h3 id={headingId} className="text-action text-foreground">
          {title}
        </h3>
        {action}
      </div>
      {children}
    </section>
  );
}

/** A group that starts closed: its name, one quiet line about what is in it, and the rest on demand. */
export function ViewerPanelFold({
  title,
  summary,
  className,
  children,
  ...props
}: Omit<ComponentProps<"div">, "title"> & { title: string; summary?: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <Collapsible open={open} onOpenChange={setOpen} className={cn("grid min-w-0", className)} {...props}>
      <CollapsibleTrigger asChild>
        <Button type="button" variant="ghost" className="-ml-2 justify-self-start pl-2">
          <ChevronRight
            aria-hidden="true"
            className={cn("transition-transform duration-(--motion-geometry)", open && "rotate-90")}
          />
          {title}
        </Button>
      </CollapsibleTrigger>
      {summary ? <p className="pl-6 text-caption text-muted-foreground tabular-nums">{summary}</p> : null}
      <CollapsibleContent className="grid min-w-0 gap-4 pt-3">{children}</CollapsibleContent>
    </Collapsible>
  );
}

/** A name on the left, its control on the right. */
export function ViewerPanelRow({
  label,
  as: Row = "div",
  className,
  children,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: ReactNode;
  /** `label` when the control inside takes its name from these words. */
  as?: "div" | "label";
  children: ReactNode;
}) {
  return (
    <Row
      className={cn("flex min-h-(--control) min-w-0 items-center justify-between gap-3 text-body", className)}
      {...(props as ComponentProps<"label"> & ComponentProps<"div">)}
    >
      <span className="min-w-0 text-foreground">{label}</span>
      {children}
    </Row>
  );
}

export function ViewerPanelSwitch({
  label,
  checked,
  onCheckedChange,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  return (
    <ViewerPanelRow as="label" label={label} {...props}>
      <Switch aria-label={label} checked={checked} onCheckedChange={onCheckedChange} />
    </ViewerPanelRow>
  );
}

export function ViewerPanelSelect({
  label,
  value,
  options,
  onValueChange,
  container,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: string;
  value: string | undefined;
  options: ReadonlyArray<{ value: string; label: string }>;
  onValueChange: (value: string) => void;
  container?: HTMLElement | null;
}) {
  return (
    <ViewerPanelRow label={label} {...props}>
      <Select value={value} onValueChange={onValueChange}>
        <SelectTrigger aria-label={label} className="max-w-3/5 min-w-0">
          <SelectValue placeholder={label} />
        </SelectTrigger>
        <SelectContent container={container} position="popper" align="end">
          <SelectGroup>
            {options.map((option) => (
              <SelectItem key={option.value} value={option.value}>
                {option.label}
              </SelectItem>
            ))}
          </SelectGroup>
        </SelectContent>
      </Select>
    </ViewerPanelRow>
  );
}

/** Label and value over a facts list, for what the picture is rather than what it can do. */
export function ViewerPanelFacts({
  rows,
  className,
  ...props
}: ComponentProps<"dl"> & { rows: ReadonlyArray<{ label: string; value: ReactNode }> }) {
  return (
    <dl className={cn("grid gap-2 text-body", className)} {...props}>
      {rows.map((row) => (
        <div key={row.label} className="flex min-w-0 items-baseline justify-between gap-4">
          <dt className="shrink-0 text-muted-foreground">{row.label}</dt>
          <dd className="min-w-0 text-right wrap-anywhere text-foreground tabular-nums">{row.value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** How the source values are spread, with the range they span and what was counted. */
export function ViewerHistogram({
  label,
  bins,
  range,
  sample,
  marker,
  className,
  ...props
}: ComponentProps<"div"> & {
  label: string;
  bins: readonly number[];
  range: string;
  sample: string;
  /** Where a threshold falls, in percent of the range. */
  marker?: number;
}) {
  const most = Math.max(1, ...bins);
  return (
    <div className={cn("grid min-w-0 gap-2", className)} {...props}>
      <div className="viewer-histogram" role="img" aria-label={label}>
        {bins.map((count, index) => (
          <span key={index} style={{ height: `${Math.max(4, (count / most) * 100)}%` }} />
        ))}
        {marker === undefined ? null : <i style={{ left: `${marker}%` }} />}
      </div>
      <div className="flex justify-between gap-3 text-caption text-muted-foreground tabular-nums">
        <span>{range}</span>
        <span>{sample}</span>
      </div>
    </div>
  );
}

/* A slider moves in whole ticks and the value is worked out from the tick. Source data has steps like 1e-7,
   where adding steps up drifts away from the value the reader asked for. */
const TICK_SLACK = 1e-9;

export const sliderTicks = (min: number, max: number, step: number): number =>
  step > 0 && max > min ? Math.max(1, Math.ceil((max - min) / step - TICK_SLACK)) : 0;

export const valueToTick = (value: number, min: number, max: number, step: number): number =>
  Number.isFinite(value) && step > 0
    ? Math.min(sliderTicks(min, max, step), Math.max(0, Math.round((value - min) / step)))
    : 0;

export const tickToValue = (tick: number, min: number, max: number, step: number): number =>
  Math.min(max, Number((min + tick * step).toPrecision(12)));

/** Where there is nothing to choose between, the handle stays at the start and cannot be moved. */
const tickRange = (min: number, max: number, step: number) => {
  const ticks = sliderTicks(min, max, step);
  return { min: 0, max: Math.max(1, ticks), step: 1, disabled: ticks === 0 };
};

type SliderEditing = {
  /** The hand is on the slider: work that can wait should wait. */
  onEditStart?: () => void;
  onEditEnd?: () => void;
};

const editingHandlers = ({ onEditStart, onEditEnd }: SliderEditing) => ({
  onPointerDown: onEditStart,
  onPointerUp: onEditEnd,
  onPointerCancel: onEditEnd,
  onKeyDown: onEditStart,
  onKeyUp: onEditEnd,
  onBlur: onEditEnd,
});

export function ViewerSlider({
  label,
  name = label,
  value,
  display,
  min,
  max,
  step = 1,
  onValueChange,
  onEditStart,
  onEditEnd,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> &
  SliderEditing & {
    label: string;
    /** The name for a screen reader, when the visible label leans on what is around it. */
    name?: string;
    value: number;
    /** The value as the screen writes it, with its unit. */
    display: string;
    min: number;
    max: number;
    step?: number;
    onValueChange: (value: number) => void;
  }) {
  return (
    <div className={cn("viewer-panel-slider grid min-w-0", className)} {...props}>
      <div className="flex min-w-0 items-baseline justify-between gap-3 text-body">
        <span className="min-w-0">{label}</span>
        <span className="viewer-slider-value">{display}</span>
      </div>
      <Slider
        aria-label={name}
        {...tickRange(min, max, step)}
        value={[valueToTick(value, min, max, step)]}
        valueText={() => display}
        onValueChange={([tick]) => onValueChange(tickToValue(tick, min, max, step))}
        {...editingHandlers({ onEditStart, onEditEnd })}
      />
    </div>
  );
}

/** Two handles on one line, for a range that is cut from both ends. */
export function ViewerRangeSlider({
  label,
  startName,
  endName,
  start,
  end,
  display,
  min,
  max,
  step = 1,
  gap = 1,
  valueText,
  onStartChange,
  onEndChange,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: string;
  startName: string;
  endName: string;
  start: number;
  end: number;
  display: string;
  min: number;
  max: number;
  step?: number;
  /** The least that has to stay between the handles, in steps. */
  gap?: number;
  valueText: (value: number) => string;
  onStartChange: (value: number) => void;
  onEndChange: (value: number) => void;
}) {
  const startTick = valueToTick(start, min, max, step);
  const endTick = valueToTick(end, min, max, step);
  return (
    <div className={cn("viewer-panel-slider grid min-w-0", className)} {...props}>
      <div className="flex min-w-0 items-baseline justify-between gap-3 text-body">
        <span className="min-w-0">{label}</span>
        <span className="viewer-slider-value">{display}</span>
      </div>
      <Slider
        thumbLabels={[startName, endName]}
        {...tickRange(min, max, step)}
        minStepsBetweenThumbs={gap}
        value={[startTick, endTick]}
        valueText={(tick) => valueText(tickToValue(tick, min, max, step))}
        onValueChange={([nextStart, nextEnd]) => {
          if (nextStart !== startTick) onStartChange(tickToValue(nextStart, min, max, step));
          if (nextEnd !== endTick) onEndChange(tickToValue(nextEnd, min, max, step));
        }}
      />
    </div>
  );
}
